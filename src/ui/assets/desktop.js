// Exchange the short-lived launcher fragment before loading the chat interface.
(async () => {
  const ticket = location.hash.slice(1);
  history.replaceState(null, "", "/chronicle/open");
  if (!/^[A-Za-z0-9_-]{43}$/.test(ticket)) return;

  const status = document.getElementById("status");
  status.textContent = "Opening your workspace…";
  try {
    const response = await fetch("/login", {
      method: "POST",
      body: new URLSearchParams({ username: "@desktop", password: ticket }),
      credentials: "same-origin",
      cache: "no-store",
      redirect: "error"
    });
    if (response.ok) {
      location.replace("/");
      return;
    }
  } catch {
    // Never replay a handoff or put its value in an error message.
  }
  status.textContent = "This launch has expired. Stop Chronicle and run app.py again.";
})();
