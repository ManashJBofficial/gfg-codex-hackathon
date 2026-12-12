# Test fixtures

Tracked fixtures are synthetic:

- `phase1_v3_parser_fixtures.json` — synthetic parser responses.
- `phase1_planner_cases.json`, `phase1_planner_supplement.json`,
  `phase1_planner_targeted_retest.json` — synthetic routing expectations.

Recording-derived evaluation cases, reviews and acceptance candidates are
private evidence. They are preserved locally under
`runtime/acceptance/legacy-fixtures/` and are excluded by `.gitignore`; the
standard regression suite does not require them.
