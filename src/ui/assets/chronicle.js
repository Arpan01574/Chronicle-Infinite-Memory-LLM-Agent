// Accessibility and orientation for the pinned Chainlit shell.
// No chat content, credentials or requests pass through this script.
(() => {
  const web = document.currentScript.dataset.web === "enabled";
  const desktop = document.currentScript.dataset.desktop === "true";
  window.addEventListener("message", event => {
    if (event.source !== window || event.origin !== location.origin) return;
    const message = event.data;
    if (message?.type !== "chronicle-thread-gone" ||
        typeof message.id !== "string" || !message.id) return;
    // Chainlit may navigate home before the deleted thread's resume request
    // finishes. Its empty shell then has no settings for the next message.
    const emptyShell = location.pathname === "/" &&
      !document.getElementById("chat-settings-open-modal");
    if (location.pathname === "/thread/" + message.id || emptyShell) {
      location.replace("/");
    }
  });
  const labels = {
    "sidebar-trigger-button": "Toggle conversation history",
    "search-chats-button": "Search conversations",
    "new-chat-button": "New conversation",
    "chat-input": "Message Chronicle",
    "chat-submit": "Send message",
    "upload-button": "Attach documents",
    "chat-settings-open-modal": "Conversation settings",
    "stop-button": "Stop response",
    "user-nav-button": "Account menu",
    "thread-options": "Conversation options"
  };

  function element(tag, text, id) {
    const node = document.createElement(tag);
    node.textContent = text;
    if (id) node.id = id;
    return node;
  }

  function enhance() {
    if (desktop && location.pathname === "/login") {
      location.replace("/chronicle/open");
      return;
    }
    for (const [id, name] of Object.entries(labels)) {
      const control = document.getElementById(id);
      if (control && !control.hasAttribute("aria-label")) {
        control.setAttribute("aria-label", name);
      }
    }

    const header = document.getElementById("header");
    if (header && !document.getElementById("chronicle-connection")) {
      const badge = element("span", web ? "Web search enabled" : "Web search off", "chronicle-connection");
      badge.title = web ? "Only /search sends a query to DuckDuckGo" : "Online searches are disabled";
      header.prepend(badge);
    }

    const mark = document.querySelector("#welcome-screen > img.logo");
    if (mark && !document.getElementById("chronicle-intro")) {
      mark.alt = "";
      const intro = element("div", "", "chronicle-intro");
      intro.append(
        element("h1", "Chronicle"),
        element("p", "Ask a question, write code or check the facts in a file.")
      );
      mark.after(intro);
    }

    document.querySelectorAll("#starters img[alt]:not([alt=''])").forEach(icon => {
      // Each starter already has an accessible text label.
      icon.alt = "";
    });
    const actions = {copy: "Copy", "thumbs-up": "Helpful", "thumbs-down": "Unhelpful", "arrow-left": "Back"};
    for (const [icon, name] of Object.entries(actions)) {
      document.querySelectorAll(`button:not([aria-label]):has(svg.lucide-${icon})`).forEach(button => {
        if (!button.textContent.trim()) button.setAttribute("aria-label", name);
      });
    }
    document.querySelectorAll("main pre code:not([tabindex])").forEach(block => {
      block.tabIndex = 0;
      block.setAttribute("aria-label", "Code or source text");
    });
  }

  let scheduled = false;
  const observer = new MutationObserver(() => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      enhance();
    });
  });
  observer.observe(document.body, { childList: true, subtree: true });
  enhance();
})();
