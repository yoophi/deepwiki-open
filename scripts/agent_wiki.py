"""Generate a DeepWiki wiki with a coding-agent CLI (Claude Code or Codex) instead of RAG.

Reuses the backend's prompts, XML structure parser and citation post-processing, and
writes the same cache file the web UI reads, so the result opens at
http://localhost:3000/local/<repo> (or /<owner>/<repo> for --type github etc.).

    uv run --project api python -m scripts.agent_wiki /path/to/repo --agent claude
"""

import argparse
import asyncio
import os
import tempfile

from api.schemas import RepoInfo, WikiCacheData, WikiPage
from api.services.wiki.content import RepoUrlContext, generate_file_url, post_process_wiki_content
from api.services.wiki.io import get_wiki_cache_path, save_wiki_cache
from api.services.wiki.prompts import build_page_prompt, build_structure_prompt
from api.services.wiki.structure import detect_default_branch, parse_wiki_structure, read_repo_file_tree
from api.services.wiki.tasks import _strip_markdown_fences

# The page prompt assumes RAG already put the files in context; an agent must read them itself.
AGENT_PREAMBLE = (
    "You are running in the root of the repository. Read the source files listed below "
    "(and any related files you need) with your tools before writing. "
    "Reply with the final Markdown page only.\n\n"
)


async def run_agent(agent: str, prompt: str, repo_dir: str, model: str | None) -> str:
    """Run one non-interactive, read-only agent turn and return its final message."""
    out_file = None
    if agent == "claude":
        cmd = ["claude", "-p", "--allowedTools", "Read,Grep,Glob", "--output-format", "text"]
    else:
        out_file = tempfile.NamedTemporaryFile(suffix=".md", delete=False).name
        cmd = ["codex", "exec", "-C", repo_dir, "-s", "read-only", "--skip-git-repo-check", "-o", out_file, "-"]
    if model:
        cmd += ["--model", model]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=repo_dir,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate(prompt.encode())
    try:
        if proc.returncode != 0:
            raise RuntimeError(f"{agent} exited {proc.returncode}: {stderr.decode()[-500:]}")
        if out_file:
            with open(out_file, encoding="utf-8") as f:
                return f.read()
        return stdout.decode()
    finally:
        if out_file:
            os.unlink(out_file)


async def generate(args) -> str:
    repo_dir = os.path.abspath(args.path)
    owner = args.owner or ("local" if args.type == "local" else None)
    repo = args.repo or os.path.basename(repo_dir.rstrip("/"))
    if not owner:
        raise SystemExit("--owner is required when --type is not local")
    repo_url = args.repo_url or repo_dir
    ctx = RepoUrlContext(type=args.type, repo_url=repo_url, default_branch=detect_default_branch(repo_dir))

    file_tree, readme = read_repo_file_tree(repo_dir)
    prompt = build_structure_prompt(owner, repo, "\n".join(file_tree), readme, not args.concise, args.language)
    print(f"[structure] {len(file_tree)} files → asking {args.agent}")
    structure = parse_wiki_structure(await run_agent(args.agent, prompt, repo_dir, args.model), not args.concise)
    print(f"[structure] {len(structure.pages)} pages: {', '.join(p.title for p in structure.pages)}")

    sema = asyncio.Semaphore(args.jobs)

    async def one(page: WikiPage) -> WikiPage:
        links = "\n".join(f"- [{p}]({generate_file_url(p, ctx)})" for p in page.filePaths)
        async with sema:
            try:
                raw = await run_agent(
                    args.agent, AGENT_PREAMBLE + build_page_prompt(page.title, links, args.language), repo_dir, args.model
                )
                content = post_process_wiki_content(_strip_markdown_fences(raw), list(page.filePaths), ctx)
                print(f"[page] done: {page.title}")
            except Exception as e:  # keep the wiki usable, like the backend's placeholder page
                content = f"Error generating content: {e}"
                print(f"[page] FAILED: {page.title}: {e}")
        return page.model_copy(update={"content": content})

    pages = await asyncio.gather(*(one(p) for p in structure.pages))
    cache = WikiCacheData(
        wiki_structure=structure,
        generated_pages={p.id: p for p in pages},
        repo=RepoInfo(owner=owner, repo=repo, type=args.type, repoUrl=repo_url,
                      localPath=repo_dir if args.type == "local" else None),
        provider=args.agent,
        model=args.model,
    )
    if not await save_wiki_cache(owner, repo, args.type, args.language, cache):
        raise SystemExit("failed to save wiki cache")
    return get_wiki_cache_path(owner, repo, args.type, args.language)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", help="local checkout of the repository")
    ap.add_argument("--agent", choices=["claude", "codex"], default="claude")
    ap.add_argument("--model")
    ap.add_argument("--type", choices=["local", "github", "gitlab", "bitbucket"], default="local")
    ap.add_argument("--owner")
    ap.add_argument("--repo")
    ap.add_argument("--repo-url", help="web URL used for file links (non-local types)")
    ap.add_argument("--language", default="en")
    ap.add_argument("--concise", action="store_true", help="4-6 pages instead of 8-12")
    ap.add_argument("--jobs", type=int, default=3, help="pages generated in parallel")
    print("saved:", asyncio.run(generate(ap.parse_args(argv))))


if __name__ == "__main__":
    main()
