"""Independently verify both exported CSV files against the source data."""

import argparse
from pathlib import Path

import duckdb


def check(
    db,
    trained=False,
    ensemble=False,
    cascade=False,
    discovery=False,
    main_only=None,
    *,
    folder=None,
):
    db.execute("SET threads=4; SET memory_limit='3GB'")

    def require_empty(query, message):
        if db.execute(query).fetchone() is not None:
            raise ValueError(message)

    if folder is not None:
        folder = Path(folder)
    elif main_only:
        folder = Path(main_only)
    elif discovery:
        folder = Path("outputs/discovery")
    elif cascade:
        folder = Path("outputs/cascade")
    elif ensemble:
        folder = Path("outputs/ensemble")
    elif trained:
        folder = Path("outputs/trained")
    else:
        folder = Path("outputs")

    for suffix in ("",) if main_only else ("", "_extra"):
        path = folder / f"answer{suffix}.csv"
        if not suffix and path.stat().st_size > 5_000_000:
            raise ValueError("answer.csv exceeds 5 MB")
        with path.open(encoding="utf-8") as file:
            if file.readline().strip() != "request_id,item_ids":
                raise ValueError("Invalid header")
        db.execute(
            f"""CREATE TABLE ans{suffix} AS SELECT request_id,
            coalesce(item_ids,'') items FROM read_csv(?, header=true,
            delim=',', all_varchar=true)""",
            [str(path)],
        )
        require_empty(
            f"""SELECT request_id FROM ans{suffix} GROUP BY request_id
            HAVING count(*)<>1""",
            "Duplicate requests",
        )
        require_empty(
            f"""SELECT 1 FROM ans{suffix} a FULL JOIN
            'data/requests{suffix}.parquet' q USING(request_id)
            WHERE a.request_id IS NULL OR q.request_id IS NULL""",
            "Wrong request set",
        )
        require_empty(
            f"""SELECT 1 FROM ans{suffix}
            WHERE items<>'' AND NOT regexp_full_match(items,'-?[0-9]+( -?[0-9]+){{0,9}}')""",
            "Invalid list",
        )
        print(
            path,
            db.execute(f"""SELECT count(*), count(*) FILTER
            (WHERE len(string_split(items,' '))<10) FROM ans{suffix}""").fetchone(),
            "(rows, short lists)",
        )
    if not main_only:
        require_empty(
            """SELECT * FROM ans EXCEPT SELECT * FROM ans_extra""", "Files disagree"
        )
    suffix = "" if main_only else "_extra"
    db.execute(f"""CREATE TABLE links AS SELECT request_id,user_id,anchor_item_id,
                unnest(string_split(items,' '))::INT item_id FROM ans{suffix}
                JOIN 'data/requests{suffix}.parquet' USING(request_id) WHERE items<>''""")
    require_empty(
        """SELECT request_id,item_id FROM links GROUP BY ALL HAVING count(*)>1""",
        "Repeated item",
    )
    db.execute("CREATE VIEW cat AS FROM 'data/catalog.parquet'")
    require_empty(
        """SELECT 1 FROM links x LEFT JOIN cat a ON x.anchor_item_id=a.item_id
        LEFT JOIN cat b ON x.item_id=b.item_id WHERE x.anchor_item_id=x.item_id
        OR a.item_id IS NULL OR b.item_id IS NULL OR a.microcat_id IS DISTINCT FROM b.microcat_id
        OR a.region_id IS DISTINCT FROM b.region_id""",
        "Ineligible item",
    )
    require_empty(
        """SELECT 1 FROM links JOIN 'data/history.parquet' USING(user_id,item_id)
        WHERE event_type='first_text_message'""",
        "Previous contact",
    )
    require_empty(
        f"""WITH short AS (
        SELECT request_id,user_id,anchor_item_id,microcat_id,region_id
        FROM ans{suffix} JOIN 'data/requests{suffix}.parquet' USING(request_id)
        JOIN cat ON anchor_item_id=item_id WHERE len(string_split(items,' '))<10
    ), possible AS (
        SELECT request_id,user_id,item_id FROM short JOIN cat USING(microcat_id,region_id)
        WHERE item_id<>anchor_item_id
    )
    SELECT 1 FROM possible ANTI JOIN links USING(request_id,item_id)
    ANTI JOIN (SELECT user_id,item_id FROM 'data/history.parquet'
               WHERE event_type='first_text_message') USING(user_id,item_id)""",
        "Short list with eligible alternatives",
    )
    print("Checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--trained", action="store_true")
    group.add_argument("--ensemble", action="store_true")
    group.add_argument("--cascade", action="store_true")
    group.add_argument("--discovery", action="store_true")
    group.add_argument("--main-only", type=Path)
    group.add_argument("--folder", type=Path, help="Check both CSVs in this directory")
    args = parser.parse_args()
    with duckdb.connect() as connection:
        check(
            connection,
            args.trained,
            args.ensemble,
            args.cascade,
            args.discovery,
            args.main_only,
            folder=args.folder,
        )
