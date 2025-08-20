chrome.webNavigation.onCompleted.addListener(async (details) => {
    const url = details.url;
    const response = await fetch("http://127.0.0.1:8000/predict/", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: url })
    });

    const data = await response.json();
    const prediction = data.predictions["Isolation Forest"];  // Example

    if (prediction === "Phishing") {
        alert(`⚠️ Warning: The site ${url} is flagged as phishing!`);
    }
}, { url: [{ schemes: ["http", "https"] }] });
