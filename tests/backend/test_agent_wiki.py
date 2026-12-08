import argparse
import asyncio
import json

import scripts.agent_wiki as aw

STRUCTURE = """<wiki_structure><title>T</title><description>D</description><pages>
<page id="page-1"><title>Overview</title><description>x</description><importance>high</importance>
<relevant_files><file_path>main.py</file_path></relevant_files><related_pages></related_pages></page>
</pages></wiki_structure>"""


def test_generate_writes_cache_the_ui_reads(tmp_path, monkeypatch):
    repo = tmp_path / "demo"
    repo.mkdir()
    (repo / "main.py").write_text("print(1)\n")
    (repo / "README.md").write_text("# demo\n")
    prompts = []

    async def fake_agent(agent, prompt, repo_dir, model):
        prompts.append(prompt)
        return STRUCTURE if len(prompts) == 1 else "```markdown\n# Overview\nbody\n```"

    saved = {}

    async def fake_save(owner, repo_name, repo_type, language, cache):
        saved.update(owner=owner, repo=repo_name, type=repo_type, cache=cache)
        return True

    monkeypatch.setattr(aw, "run_agent", fake_agent)
    monkeypatch.setattr(aw, "save_wiki_cache", fake_save)
    args = argparse.Namespace(path=str(repo), agent="claude", model=None, type="local", owner=None,
                              repo=None, repo_url=None, language="en", concise=True, jobs=2)
    asyncio.run(aw.generate(args))

    assert (saved["owner"], saved["repo"], saved["type"]) == ("local", "demo", "local")
    assert prompts[1].startswith(aw.AGENT_PREAMBLE)
    page = saved["cache"].generated_pages["page-1"]
    assert "```" not in page.content and "# Overview" in page.content
    json.loads(saved["cache"].model_dump_json())
