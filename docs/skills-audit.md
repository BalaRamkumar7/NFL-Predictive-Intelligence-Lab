# Skills & tools audit

Audited 2026-10-21 in the build environment (cloud Linux workspace, Python 3.13, Node 22). Every entry below was checked against the actual installation, not the plugin's marketing description.

## Bright Data plugin — 21 skills installed, 0 usable here

All 21 skill folders exist under `/mnt/skills/plugin-files/brightdata-plugin/skills/` and their `SKILL.md` files were read:

| Skill | What it actually does | Requires | Role in this project |
|---|---|---|---|
| agent-onboarding | Installs `bdata` CLI, skill bundle, API key | Bright Data account | Setup only |
| bright-data-mcp | Routes all web ops through Bright Data MCP | MCP server + key | Source discovery / scraping when run locally |
| brightdata-cli | `bdata scrape / search / pipelines` | CLI + `BRIGHTDATA_API_KEY` | Same |
| search, discover-api, live-research, rag-pipeline | SERP and intent-ranked discovery | CLI/API + key | Source discovery, news extraction |
| scrape, data-feeds, scraper-builder, scraper-studio | Page scraping / prebuilt scrapers | CLI + key | Injury/news pages without an API |
| python-sdk-best-practices, js-sdk-best-practices, bright-data-best-practices, proxy, brd-browser-debug | Integration guidance | key | Reference only |
| brand-listening, competitive-intel, price-comparison, seo-audit, design-mirror | Marketing/retail workflows | key | Not relevant |

**Status:** no `BRIGHTDATA_API_KEY` in the environment, no `bdata`/`brightdata` binary, no Bright Data MCP server connected, and `api.brightdata.com` returns 403 from the sandbox egress proxy. **No Bright Data call was made.** It is wired as a disabled source in `configs/sources.toml`. It is also not needed for the core dataset: nflverse publishes the same information as maintained bulk files, which the brief says to prefer.

Where Bright Data would add genuine value once you run locally with a key: timestamped injury/practice reports and team announcements (the nflverse feed is weekly-granular), and news extraction for QB/coach changes.

## Other capabilities used

| Capability | Status | Used for |
|---|---|---|
| Bash, file tools | available | Entire build |
| pandas 3.0, numpy, scipy, scikit-learn 1.9 | preinstalled | Processing, models |
| duckdb 2.0, pyarrow 26, lightgbm 4.7, pytest, fastapi | installed via pip | Storage, GBM, tests, API |
| Playwright + Chromium (`/opt/pw-browsers`) | available | Rendering checks of the dashboard |
| WebSearch / WebFetch | available | Not needed: sources were verified by direct download |
| GitHub release downloads (github.com) | **reachable** | All nflverse data |
| ESPN API, NFL.com, Pro-Football-Reference, Open-Meteo, NWS, The Odds API, Kaggle | **403 from sandbox proxy** | Documented, disabled |
| Artifact publishing | available | Hosting the dashboard |
| Scheduled tasks | available in the app | Optional recurring refresh (not set up without your OK) |
| Gmail / Calendar / Picsart connectors | connected but irrelevant | — |

Installed skills consulted: `artifact-design` (dashboard page contract). Others (xlsx, docx, data:* plugins) were not needed.
