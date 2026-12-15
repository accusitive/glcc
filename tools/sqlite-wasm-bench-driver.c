// SQLite wasm benchmark driver: included after sqlite3.c in a
// single translation unit (see tools/sqlite-wasm-bench.bash).
// bench_run() exercises inserts, indexes, aggregates, joins,
// updates and deletes against an in-memory database and returns
// an FNV-1a checksum over every result cell, so glcc and clang
// builds can be verified bit-identical while timing them.

typedef unsigned long long bench_u64;
static bench_u64 bench_h;
static void bench_mix(bench_u64 x) {
    bench_h ^= x + 0x9e3779b97f4a7c15ULL + (bench_h << 6) + (bench_h >> 2);
}
static void bench_mixs(const char *s) {
    if (!s) {
        bench_mix(0xdeadbeefULL);
        return;
    }
    while (*s) bench_mix((unsigned char)*s++);
}
static int bench_cb(void *u, int n, char **vals, char **cols) {
    (void)u;
    (void)cols;
    for (int i = 0; i < n; i++) bench_mixs(vals[i]);
    return 0;
}

__attribute__((used))
long long bench_run(void) {
    sqlite3 *db = 0;
    char *err = 0;
    bench_h = 1469598103934665603ULL;
    if (sqlite3_open(":memory:", &db) != SQLITE_OK) return -1;
    sqlite3_exec(db, "PRAGMA journal_mode=MEMORY; PRAGMA synchronous=OFF;", 0, 0, &err);
    sqlite3_exec(db, "CREATE TABLE t(id INTEGER PRIMARY KEY, grp INT, val INT, txt TEXT);", 0, 0, &err);
    sqlite3_exec(db, "BEGIN", 0, 0, &err);
    sqlite3_stmt *st = 0;
    sqlite3_prepare_v2(db, "INSERT INTO t VALUES(?1,?2,?3,?4)", -1, &st, 0);
    for (int i = 0; i < 200000; i++) {
        sqlite3_bind_int(st, 1, i);
        sqlite3_bind_int(st, 2, i % 97);
        sqlite3_bind_int(st, 3, (int)(((unsigned)i * 2654435761u) >> 8));
        sqlite3_bind_text(st, 4, "row-value", -1, SQLITE_TRANSIENT);
        sqlite3_step(st);
        sqlite3_reset(st);
    }
    sqlite3_finalize(st);
    sqlite3_exec(db, "COMMIT", 0, 0, &err);
    sqlite3_exec(db, "CREATE INDEX ig ON t(grp)", 0, 0, &err);
    sqlite3_exec(db, "SELECT SUM(val), COUNT(*), MIN(val), MAX(val) FROM t", bench_cb, 0, &err);
    sqlite3_exec(db, "SELECT grp, SUM(val), COUNT(*) FROM t GROUP BY grp ORDER BY grp", bench_cb, 0, &err);
    sqlite3_exec(db, "SELECT SUM(a.val) FROM t a JOIN t b ON a.grp=b.grp AND b.id=a.id+1 WHERE a.id<50000", bench_cb, 0, &err);
    sqlite3_exec(db, "UPDATE t SET val=val+7 WHERE grp=42", 0, 0, &err);
    sqlite3_exec(db, "SELECT SUM(val) FROM t WHERE grp=42", bench_cb, 0, &err);
    sqlite3_exec(db, "DELETE FROM t WHERE id % 9973 = 0", 0, 0, &err);
    sqlite3_exec(db, "SELECT COUNT(*) FROM t", bench_cb, 0, &err);
    if (err) bench_mixs(err);
    sqlite3_close(db);
    return (long long)bench_h;
}
