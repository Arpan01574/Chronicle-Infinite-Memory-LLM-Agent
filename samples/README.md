# Sample documents

## Stargazing night

Attach [the club notice](stargazing-night.txt) with “When and where does the stargazing group meet?” Open the source. Then try “From my files, where will the stargazing group go if the sky is cloudy?” Parking prices are absent, so the agent should decline to quote a price.

## Project Aurora

Aurora is a fictional document-processing project. The technology list in its brief describes Aurora. Chronicle uses Django for its own API.

1. Attach `project-aurora.pdf` and ask “What is Project Aurora, which technologies does it use and what is its budget?” The equivalent `project-aurora.md` is an alternative input. Load only one copy.
2. Check sections 01 and 02 of AUR-01. The budget is INR 250,000. Run `/calc round(250000/3, 2)` to verify the rounded monthly allocation of INR 83,333.33. Three rounded entries leave INR 0.01 to reconcile.
3. Ask `/search-docs Project Aurora budget` for source text without generation. Ask `/ask Who is the vendor?` separately. The brief does not supply that information.
4. With the PDF still current, attach `project-aurora-update.md` and send `/replace project-aurora.pdf`. If you started with Markdown, use `/replace project-aurora.md`. Wait for indexing. The library keeps the original logical filename.
5. Repeat the budget question. Section 02 of AUR-02 gives INR 300,000 and INR 100,000 per month. Check that the source version changed. Use section 03 for a technical summary. Sections 04 and 05 cover milestones and risks.

The selectable PDF contains all five sections on page 1, including the rupee symbol. With Markdown, use the passage text and section heading to identify the source. After replacement the logical filename may still end in `.pdf`. Inspect the revision and current passage, since the filename alone cannot prove which budget was used.

The files contain fictional data and can be shared with the demo. See the [CLI walkthrough](../docs/guides/operations.md) and [project notes](../docs/guides/notices.md).
