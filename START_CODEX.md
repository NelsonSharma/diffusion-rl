# Starting the first Codex task

## Owner checklist
1. Create a GitHub repository under your account, preferably private. Working name: diffusion-rl; choose another if preferred. This archive does not create, access or change repository settings.
2. Extract the ZIP contents directly into the repository root (not a nested folder). If a starter README or AGENTS.md already exists, review and replace/merge intentionally before committing these files. Commit the documents to the default branch.
3. Authorize Codex to access that repository and select/configure a Codex Cloud environment (or use the Codex CLI/IDE against your local clone). A clean compatible Python environment is fine at this stage. No simulator or GPU training requirement. Codex may need approved network access to the upstream public repository/dependencies; if unavailable, report the blocker and ask for a permitted source route, not an improvised rewrite.
4. Start a new implementation task from the current default branch. Use the task prompt below.
5. Review resulting branch/PR, source provenance, tests, and any changes to design decisions. Merge when satisfied. Continue from the latest merged state.

Official documentation: https://help.openai.com/en/articles/20001545-using-codex-cloud

## First task prompt (once you want implementation to start)

> Read AGENTS.md, README.md, DESIGN.md, ALGORITHMS.md, UPSTREAM.md, ROADMAP.md, DECISIONS.md and THIRD_PARTY_NOTICES.md in this repository. These files are the complete project handoff; do not rely on any previous chat. Begin Phase 1 of ROADMAP.md only. Audit the pinned FlowRL source at the specified revision and verify licensing/dependencies. Prefer selective reuse, preserving the original algorithm mathematics. Set up the minimal standalone Python/JAX package and isolate DPMD/DPPO with needed shared components and generic math helpers. Do not retain conventional RL agents, offline/flow-only agents, environments, benchmark-specific code, or experiment dependencies. Do not force discrete support or new architectures at this stage. Perform applicable CPU import and unit smoke tests, record actual outcomes and remaining issues, and update source provenance and roadmap status. Keep this as a reviewable development branch/PR, with no merge or publication unless I authorize it. Ask me if a substantive mathematical or scope decision is required.

If you want only a read-only first task, replace the implementation sentence with: "Conduct a source and dependency audit for phase 1 and propose an extraction patch plan; do not modify the repository."

## How continuity works

GitHub is the canonical durable source for the selected code and decisions. Codex tasks may not share conversational context, uncommitted working files, or prior private reasoning. AGENTS.md provides persistent repository-level instructions; the other documents contain the specification and the starting state. Commit documentation decisions together with changes (or in a separate approved PR) to preserve cross-task continuity. Start future tasks from the latest merged revision; give a scoped task referencing ROADMAP.md and relevant files. No prior conversation link is required. Do not include secrets, chat transcripts, or unrelated project information.

The owner creates/controls the repository and permissions; implementation work uses approved repository access. This bootstrap has no code changes or tests to run yet.
