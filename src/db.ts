// Local database, schema versioned from day one. Migrations are numbered
// and applied in order; never edit a shipped migration, add a new one.
// Lazy-required: app must open even if the native DB module fails.
let db: any = null;
let dbFailed = false;

const MIGRATIONS: string[] = [
  // v1: placement result + pronunciation attempts
  `CREATE TABLE IF NOT EXISTS placement (
     id INTEGER PRIMARY KEY CHECK (id = 1),
     level TEXT NOT NULL,
     ielts_estimate TEXT NOT NULL,
     score INTEGER NOT NULL,
     done_at TEXT NOT NULL
   );
   CREATE TABLE IF NOT EXISTS attempts (
     id INTEGER PRIMARY KEY AUTOINCREMENT,
     word TEXT NOT NULL,
     focus TEXT NOT NULL,
     overall REAL NOT NULL,
     heard TEXT NOT NULL,
     unit_scores TEXT NOT NULL,
     created_at TEXT NOT NULL
   );`,
];

export function getDb(): any {
  if (db) return db;
  if (dbFailed) return null;
  try {
    const SQLite = require('expo-sqlite');
    db = SQLite.openDatabaseSync('english-tutor.db');
  db.execSync(
    'CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);',
  );
  const row = db.getFirstSync(
    'SELECT MAX(version) AS v FROM schema_migrations',
  );
  const current = row?.v ?? 0;
  for (let v = current; v < MIGRATIONS.length; v++) {
    db.execSync(MIGRATIONS[v]);
    db.runSync('INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)', [
      v + 1,
      new Date().toISOString(),
    ]);
  }
    return db;
  } catch {
    dbFailed = true;
    db = null;
    return null;
  }
}

export type Placement = { level: string; ielts_estimate: string; score: number };

export function loadPlacement(): Placement | null {
  try {
    return getDb()?.getFirstSync('SELECT level, ielts_estimate, score FROM placement WHERE id = 1') ?? null;
  } catch {
    return null;
  }
}

export function savePlacement(level: string, ielts: string, score: number) {
  try {
    getDb()?.runSync(
      'INSERT OR REPLACE INTO placement (id, level, ielts_estimate, score, done_at) VALUES (1, ?, ?, ?, ?)',
      [level, ielts, score, new Date().toISOString()],
    );
  } catch {
    // Placement still works for this session if storage fails.
  }
}

export function saveAttempt(word: string, focus: string, overall: number, heard: string, unitScores: string) {
  try {
    getDb()?.runSync(
      'INSERT INTO attempts (word, focus, overall, heard, unit_scores, created_at) VALUES (?, ?, ?, ?, ?, ?)',
      [word, focus, overall, heard, unitScores, new Date().toISOString()],
    );
  } catch {
    // Scoring result is already on screen; storage is best-effort in v1.
  }
}
