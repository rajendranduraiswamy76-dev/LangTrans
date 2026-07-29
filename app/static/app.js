const inputText = document.getElementById("inputText");
const translateBtn = document.getElementById("translateBtn");
const translationOutput = document.getElementById("translationOutput");
const contextList = document.getElementById("contextList");
const statusText = document.getElementById("status");

async function translate() {
  const text = inputText.value.trim();
  if (!text) {
    statusText.textContent = "Please enter English text.";
    return;
  }

  statusText.textContent = "Translating...";
  translateBtn.disabled = true;

  try {
    const response = await fetch("/api/translate", {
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
    data.contexts.forEach((item) => {
      const li = document.createElement("li");
      li.textContent = `${item.english_term} -> ${item.tamil_hint} [${item.domain}] score=${item.score}`;
      contextList.appendChild(li);
    });
    statusText.textContent = "Done";
  } catch (error) {
    statusText.textContent = "Error: " + error.message;
  } finally {
    translateBtn.disabled = false;
  }
}

translateBtn.addEventListener("click", translate);
