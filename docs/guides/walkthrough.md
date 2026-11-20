# Plan a stargazing night

[Home](../../README.md) · [Local player](../assets/demo/index.html) · [Club notice](../../samples/stargazing-night.txt) · [MemGPT guide](../research/memgpt.md)

## Follow along

Run `python app.py videos` for the narrated demo. To repeat the actions yourself, [start Chronicle](../../README.md#quick-start) in a disposable workspace with memory and document search enabled. Keep web search off.

Copy one message at a time. The wording below matches the demo. Responses can vary.

| Action or check | Message |
| --- | --- |
| Start in General Assistant | `Call me Mira Patel.` |
| Choose **New conversation** and confirm | `What is my full name? Just the name, please.` |
| Keep web search off | `Which planet is best known for its rings? One sentence.` |
| Look for the Calculator label on the reply | `Calculate 24 / 6` |
| Choose **Settings → Python Coder → Confirm** | `In Python, write per_scope(visitors, scopes) returning visitors / scopes. Add print(per_scope(24, 6)). Use one short code block.` |
| Start a fresh chat and attach [the notice](../../samples/stargazing-night.txt) | `When and where does the stargazing group meet?` |
| Open the page link, then ask about the backup plan | `From my files, where will the stargazing group go if the sky is cloudy?` |
| Export the weather plan and select **report.pdf** to download it | `/pdf last` |
| Check the search and model counts on this reply | `From my files, how much does parking cost?` |

## Check the answer

| What to inspect | What you can verify |
| --- | --- |
| [New conversation](../assets/screenshots/remembered.png) | The answer uses Mira’s name from her saved profile. Her first conversation stays in the sidebar. |
| [Settings](../assets/screenshots/permissions.png) | The mode changes how the assistant responds. Model write permissions have separate switches. |
| [Python](../assets/screenshots/python.png) | The function divides 24 by 6. Chronicle displays the proposed code. Before using it, consider zero telescopes and uneven groups. |
| [Attachment](../assets/screenshots/meet-written.png) | The notice and the question appear together in the composer. Submit them together. |
| [Source panel](../assets/screenshots/check-source.png) | Choose **Source 1 · page 1**. Check the east gate, 7:30 pm and the planetarium in the original passage. |
| [PDF](../assets/screenshots/export.png) | The downloaded report includes the previous answer about cloudy weather. |
| [Missing information](../assets/screenshots/no-price.png) | The notice gives no parking price. The reply shows one local search and zero model calls. |

## How the demo was recorded

Two local Chrome sessions show the same fictional event. The dark view covers chat and code. The light view starts a fresh conversation for the club notice. Playwright drove the pointer, keystrokes and file selection in the running app. Chronicle and its local services produced the replies. The PDF was downloaded and its text checked.

The edit joins the sessions and adjusts typing and waiting times for narration. Use the [evaluation results](../evaluation/README.md) to assess latency and reliability.
