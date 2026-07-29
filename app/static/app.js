const inputText = document.getElementById("inputText");
const translateBtn = document.getElementById("translateBtn");
const translationOutput = document.getElementById("translationOutput");
const contextList = document.getElementById("contextList");
const statusText = document.getElementById("status");
const apiBase = window.location.origin;

if (window.location.protocol === "file:") {
  statusText.textContent =
    "Open this app via http://127.0.0.1:8000 (or your running port), not as a local file.";
}

async function translate() {
  const text = inputText.value.trim();
  if (!text) {
    statusText.textContent = "Please enter English text.";
    return;
  }

  statusText.textContent = "Translating...";
  translateBtn.disabled = true;

  try {
    const response = await fetch(`${apiBase}/api/translate`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ text }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(errorText || "Translation failed");
    }

    const data = await response.json();
    translationOutput.textContent = data.translated_text;
    contextList.innerHTML = "";
    if (!data.contexts.length) {
      const li = document.createElement("li");
      li.textContent = "No relevant context found for this sentence.";
      contextList.appendChild(li);
    } else {
      data.contexts.forEach((item) => {
        const li = document.createElement("li");
        li.textContent = `${item.english_term} -> ${item.tamil_hint} [${item.domain}] score=${item.score}`;
        contextList.appendChild(li);
      });
    }
    statusText.textContent = "Done";
  } catch (error) {
    const hint =
      "Check that the API server is running and you opened the app from the same URL/port.";
    statusText.textContent = `Error: ${error.message}. ${hint}`;
  } finally {
    translateBtn.disabled = false;
  }
}

translateBtn.addEventListener("click", translate);
