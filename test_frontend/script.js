async function searchProducts() {

    const query =
        document.getElementById(
            "query"
        ).value;

    const response =
        await fetch(
            "http://localhost:5000/search",
            {
                method: "POST",

                headers: {
                    "Content-Type":
                    "application/json"
                },

                body: JSON.stringify({
                    query
                })
            }
        );

    const data =
        await response.json();

    const resultsDiv =
        document.getElementById(
            "results"
        );

    resultsDiv.innerHTML = "";

    data.results.forEach(
        (product) => {

            resultsDiv.innerHTML += `
                <div>
                    <h3>
                        ${product.title}
                    </h3>

                    <p>
                        Score:
                        ${product.hybrid_score}
                    </p>

                    <hr>
                </div>
            `;
        }
    );
}