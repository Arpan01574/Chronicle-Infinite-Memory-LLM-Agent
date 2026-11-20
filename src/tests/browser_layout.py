"""Authenticated Playwright assertions shared by the local browser smoke."""

from io import BytesIO
from pypdf import PdfReader


def check_layout(page):
    page.locator("#chronicle-intro").wait_for()
    assert page.get_by_text("Web search off", exact=True).count() == 1
    assert page.evaluate("""() => performance.getEntriesByType('resource').some(
        entry=>new URL(entry.name).pathname==='/public/custom.css')""")
    assert (
        page.locator("#chat-input").get_attribute("aria-label") == "Message Chronicle"
    )
    for key, file in [
        ("learn-a-concept", "teacher"),
        ("inspect-memory", "search"),
        ("explore-this-library", "document"),
        ("review-python", "code"),
    ]:
        icon = page.locator(f"#starter-{key} img")
        assert icon.get_attribute("src").endswith(f"/public/{file}.svg")
        assert icon.evaluate("image=>image.complete && image.naturalWidth>0")
    page.emulate_media(reduced_motion="reduce")
    for theme in ("Light", "Dark"):
        page.locator("#theme-toggle").click()
        page.get_by_text(theme + " Theme", exact=True).click()
        page.wait_for_function(
            "theme=>document.documentElement.classList.contains(theme)",
            arg=theme.lower(),
        )
        # Compare the actual panel and text after all theme styles are applied.
        contrast = page.locator("#starter-review-python").evaluate("""button=>{
            const luminance=rgb=>rgb.match(/\\d+/g).slice(0,3).reduce((sum,n,i)=>{
                let x=n/255;
                return sum+[0.2126,0.7152,0.0722][i]*(x<=.04045?x/12.92:((x+.055)/1.055)**2.4);
            },0);
            const style=getComputedStyle(button);
            const a=luminance(style.color),b=luminance(style.backgroundColor);
            return (Math.max(a,b)+.05)/(Math.min(a,b)+.05);
        }""")
        assert contrast >= 4.5
        assert page.locator("#starters button").first.evaluate(
            "e=>parseFloat(getComputedStyle(e).transitionDuration)<.001"
        )
        page.set_viewport_size(dict(width=375, height=812))
        assert page.evaluate("""() => ['#header','#chat-input','#starters','#message-composer'].every(
          s=>{const n=document.querySelector(s),r=n.getBoundingClientRect();return r.left>=0 && r.right<=innerWidth && n.scrollWidth<=n.clientWidth+1})""")
        page.set_viewport_size(dict(width=1280, height=800))
        print("Verified", theme, "starter contrast", round(contrast, 2), flush=True)
    box = page.locator("#chat-input")
    box.focus()
    page.keyboard.press("Tab")
    page.wait_for_function("document.activeElement?.id==='upload-button'")
    assert page.locator("#upload-button").evaluate(
        "n=>getComputedStyle(n).outlineStyle==='solid'"
    )
    page.keyboard.press("Tab")
    page.wait_for_function("document.activeElement?.id==='chat-settings-open-modal'")
    page.keyboard.press("Enter")
    page.locator("#mode").wait_for()
    assert page.locator("#model_edits").get_attribute("aria-checked") == "false"
    assert page.locator("#archive_edits").get_attribute("aria-checked") == "false"
    page.keyboard.press("Escape")
    page.locator("#mode").wait_for(state="hidden")
    page.emulate_media(reduced_motion="no-preference")


def check_print(page):
    page.emulate_media(media="print")
    assert not page.locator("#message-composer").is_visible()
    pages = PdfReader(BytesIO(page.pdf(format="A4"))).pages
    transcript = " ".join(" ".join(p.extract_text().split()) for p in pages)
    assert "317" in transcript and "713" in transcript
    page.emulate_media(media="screen")
    print("Printable transcript", len(pages), "pages", flush=True)


def delete_active(page):
    page.locator("#chat-settings-open-modal").click()
    page.locator("#memory").click()
    page.locator("#confirm").click()
    page.get_by_text("Settings saved", exact=False).last.wait_for()
    page.locator("#chat-settings-open-modal").click()
    assert page.locator("#memory").get_attribute("aria-checked") == "false"
    page.keyboard.press("Escape")
    page.locator("#thread-history button").first.hover()
    page.locator("#thread-options").first.click()
    page.get_by_text("Delete", exact=True).last.click()
    page.get_by_role("button", name="Confirm", exact=True).last.click()
    page.locator("#chronicle-intro").wait_for()
    page.locator("#chat-settings-open-modal").wait_for()
    assert not page.locator(".message-content").count()
    print("Deleted active conversation and returned to an empty chat", flush=True)
