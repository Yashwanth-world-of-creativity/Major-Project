// script.js

async function searchProducts() {
    const query = document.getElementById("searchInput").value.trim();

    if (!query) return; // prevent empty searches

    try {
        const response = await fetch("http://localhost:5000/search", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ query })
        });

        const data = await response.json();

        // Switch to results page
        document.getElementById("landingPage").classList.add("hidden");
        document.getElementById("resultsPage").classList.remove("hidden");

        const resultsDiv = document.getElementById("resultsList");
        resultsDiv.innerHTML = "";

        if (data.success && data.results.length > 0) {
            data.results.forEach((product) => {
                resultsDiv.innerHTML += `
                    <div class="result-card">
                        <div class="card-content">
                            <div class="card-left">
                                <h3 class="product-name">${product.title}</h3>
                                <p class="product-meta">Hybrid Score: <span>${product.hybrid_score}</span></p>
                            </div>
                        </div>
                    </div>
                `;
            });
        } else {
            resultsDiv.innerHTML = `<p>No results found for "${query}".</p>`;
        }
    } catch (err) {
        console.error("Search error:", err);
        alert("Something went wrong while searching. Check if the backend is running.");
    }
}

// Attach event listeners
document.getElementById("searchBtn").addEventListener("click", searchProducts);

document.getElementById("searchInput").addEventListener("keypress", (e) => {
    if (e.key === "Enter") {
        searchProducts();
    }
});
