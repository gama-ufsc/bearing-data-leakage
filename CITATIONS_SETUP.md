# Citation badge + chart (OpenAlex)

1. Get a free API key at https://openalex.org/settings/api
2. Repo → Settings → Secrets and variables → Actions → New repository secret
   - Name: `OPENALEX_API_KEY`
3. Copy `scripts/citations_badge.py` and `.github/workflows/citations.yml` into the repo
   (`WORK_IDS` is already set to 10.1016/j.ymssp.2026.114640).
4. Repo → Settings → Actions → General → Workflow permissions → "Read and write permissions".
5. Actions tab → "Update citations" → Run workflow. After that it runs every Monday.

README snippet (replace USER/REPO):

```markdown
[![Citations](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/USER/REPO/main/citations/badge.json)](https://doi.org/10.1016/j.ymssp.2026.114640)

![Citations over time](citations/citations.svg)
```
