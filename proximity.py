"""Short time-distance links between recent seeds and other buyers' listings."""

import argparse
from pathlib import Path
from time import monotonic

import duckdb


def prepare(db):
    """Use only the last action on each listing in the ten-day graph."""
    sql = db.execute
    sql("""CREATE OR REPLACE TEMP TABLE seeds AS
        SELECT g,u,m,r,i,exp(-last_age/172800.)/(1+0.25*(recent-1)) w
        FROM contexts JOIN activity USING(u,m,r) WHERE recent<=12""")
    sql("""CREATE OR REPLACE TEMP TABLE peer_seeds AS
        SELECT g,s.u buyer,e.u,m,r,e.i seed,e.age,w/sqrt(4+reach) weight
        FROM seeds s JOIN edges e USING(m,r,i) JOIN audience USING(i)
        WHERE s.u<>e.u""")


def build(db, part, total):
    # Each seed sees the same peer's other activity on both sides of the
    # event. Fixed six-hour session boundaries need not separate close events.
    # Integer accumulation keeps the order of parallel reductions irrelevant.
    db.execute(f"""CREATE OR REPLACE TEMP TABLE proximity AS
        WITH pairs AS (
            SELECT p.g,e.i,p.u,p.seed,e.age,e.action,p.age-e.age dt,p.weight
            FROM (FROM peer_seeds WHERE hash(buyer)%{total}={part}) p
            JOIN edges e USING(u,m,r)
            WHERE e.i<>p.seed AND abs(p.age-e.age)<=3600
        ), links AS (
            SELECT g,i,sum(round(1e8*weight*exp(-age/432000.)
                 /(1+abs(dt)/75.)*(1+0.25*(action-1))))::BIGINT close_w,
                sum(round(1e8*weight*exp(-age/216000.)
                 /(1+abs(dt)/300.)*if(dt>0,1.0,0.2)*if(action=3,3,1)))::BIGINT next_w,
                count(distinct u) supporters, count(distinct seed) hits
            FROM pairs GROUP BY g,i
        ), eligible AS (
            SELECT g,i,close_w,next_w,supporters,hits,
                close_w/(5+reach)**0.4 scaled,
                next_w/(5+reach)**0.4 directed
            FROM links JOIN contexts USING(g) JOIN pool USING(m,r,i)
            JOIN audience USING(i) WHERE i<>a
        ) SELECT * FROM eligible
            QUALIFY row_number() OVER(PARTITION BY g ORDER BY scaled DESC,i)<=250
                OR row_number() OVER(PARTITION BY g ORDER BY directed DESC,i)<=100""")


def snapshot(day):
    path = Path(f"outputs/proximity{day}.parquet")
    if path.exists():
        raise FileExistsError(path)
    start = monotonic()
    with duckdb.connect(f"outputs/snap{day}.db", read_only=True) as db:
        db.execute(
            "SET threads=4; SET memory_limit='3GB'; SET enable_progress_bar=false"
        )
        prepare(db)
        for part in range(4):
            build(db, part, 4)
            db.execute(
                (
                    "CREATE TEMP TABLE results AS "
                    if not part
                    else "INSERT INTO results "
                )
                + "FROM proximity"
            )
            print("Links", day, part, round(monotonic() - start), flush=True)
        db.execute(
            f"COPY (FROM results ORDER BY g,i) TO '{path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("days", nargs="+", type=int, choices=range(1, 7))
    for day in parser.parse_args().days:
        snapshot(day)
