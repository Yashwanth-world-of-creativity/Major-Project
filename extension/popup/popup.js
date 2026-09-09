/**
 * Smart Suggestions AI - Popup Controller Script
 */

document.addEventListener("DOMContentLoaded", () => {
    // UI Element References
    const statusIndicator = document.getElementById("statusIndicator");
    const pageTitleText = document.getElementById("pageTitleText");
    const searchInput = document.getElementById("searchInput");
    const searchBtn = document.getElementById("searchBtn");

    // Views
    const loadingState = document.getElementById("loadingState");
    const resultsState = document.getElementById("resultsState");
    const emptyState = document.getElementById("emptyState");
    const unsupportedState = document.getElementById("unsupportedState");
    const errorState = document.getElementById("errorState");
    const errorTitle = document.getElementById("errorTitle");
    const errorMessage = document.getElementById("errorMessage");
    const retryBtn = document.getElementById("retryBtn");

    // Featured Card Elements
    const featuredMatch = document.getElementById("featuredMatch");
    const featuredTitle = document.getElementById("featuredTitle");
    const featuredRating = document.getElementById("featuredRating");
    const featuredSentiment = document.getElementById("featuredSentiment");
    const featuredStore = document.getElementById("featuredStore");
    const featuredReason = document.getElementById("featuredReason");
    const featuredCta = document.getElementById("featuredCta");
    const thumbsUpBtn = document.getElementById("thumbsUpBtn");
    const thumbsDownBtn = document.getElementById("thumbsDownBtn");

    // Alternatives List
    const alternativesList = document.getElementById("alternativesList");

    let currentFeaturedProductId = null;
    let currentContext = null;

    /**
     * Switch visible UI state
     */
    function showState(viewName) {
        [loadingState, resultsState, emptyState, unsupportedState, errorState].forEach(view => {
            if (view) view.classList.add("hidden");
        });

        if (viewName === "loading") loadingState?.classList.remove("hidden");
        if (viewName === "results") resultsState?.classList.remove("hidden");
        if (viewName === "empty") emptyState?.classList.remove("hidden");
        if (viewName === "unsupported") unsupportedState?.classList.remove("hidden");
        if (viewName === "error") errorState?.classList.remove("hidden");
    }

    /**
     * Updates header status indicator (Online vs Offline)
     */
    function setOnlineStatus(isOnline) {
        if (!statusIndicator) return;
        if (isOnline) {
            statusIndicator.classList.remove("offline");
            statusIndicator.querySelector(".status-text").innerText = "Online";
        } else {
            statusIndicator.classList.add("offline");
            statusIndicator.querySelector(".status-text").innerText = "Offline";
        }
    }

    /**
     * Renders recommendations payload
     */
    function renderRecommendations(response) {
        if (!response || !response.success) {
            setOnlineStatus(false);
            const err = response?.error || {};
            errorTitle.innerText = err.code === "NETWORK_ERROR" ? "Backend Server Offline" : "Error Fetching Suggestions";
            errorMessage.innerText = err.message || "Unable to reach FastAPI backend.";
            showState("error");
            return;
        }

        setOnlineStatus(true);
        const list = response.recommendations || [];

        if (list.length === 0) {
            showState("empty");
            return;
        }

        // Render Featured #1 Recommendation
        const topItem = list[0];
        currentFeaturedProductId = topItem.product_id;

        featuredMatch.innerText = `${topItem.match_percentage}% Match`;
        featuredTitle.innerText = topItem.title || "Featured Recommendation";
        featuredRating.innerText = `★ ${topItem.rating || 4.5}`;
        featuredSentiment.innerText = topItem.sentiment_score >= 0.7 ? "Positive Sentiment" : "Moderate Sentiment";
        featuredStore.innerText = topItem.store || "Amazon";
        featuredReason.innerText = topItem.reason || "High semantic match with product context.";
        featuredCta.href = topItem.url || "#";

        // Reset feedback button highlights
        thumbsUpBtn.classList.remove("active");
        thumbsDownBtn.classList.remove("active");

        // Render Alternative Recommendations (items 2..N)
        alternativesList.innerHTML = "";
        const alternatives = list.slice(1);

        if (alternatives.length === 0) {
            document.querySelector(".alternatives-section")?.classList.add("hidden");
        } else {
            document.querySelector(".alternatives-section")?.classList.remove("hidden");
            alternatives.forEach(item => {
                const itemEl = document.createElement("div");
                itemEl.className = "alt-item";
                itemEl.innerHTML = `
                    <div class="alt-info">
                        <div class="alt-title" title="${item.title}">${item.title}</div>
                        <div class="alt-meta">★ ${item.rating || 4.5} • ${item.store || "Amazon"}</div>
                    </div>
                    <span class="alt-score">${item.match_percentage}%</span>
                `;
                itemEl.addEventListener("click", () => {
                    if (item.url) window.open(item.url, "_blank");
                });
                alternativesList.appendChild(itemEl);
            });
        }

        showState("results");
    }

    /**
     * Triggers recommendation pipeline request via background service worker
     */
    function fetchSuggestions(queryOverride = "") {
        showState("loading");

        const messagePayload = {
            type: "REQUEST_RECOMMENDATIONS",
            payload: {
                query: queryOverride,
                page_context: currentContext,
                top_k: 5
            }
        };

        chrome.runtime.sendMessage(messagePayload, (response) => {
            if (chrome.runtime.lastError) {
                console.warn("[SmartSuggestions] Runtime message error:", chrome.runtime.lastError);
                setOnlineStatus(false);
                errorTitle.innerText = "Background Worker Error";
                errorMessage.innerText = chrome.runtime.lastError.message;
                showState("error");
                return;
            }

            renderRecommendations(response);
        });
    }

    /**
     * Initializes popup and extracts page context
     */
    function init() {
        showState("loading");

        // Ask background worker for active tab context
        chrome.runtime.sendMessage({ type: "EXTRACT_PAGE_CONTEXT" }, (res) => {
            if (res && res.success && res.context) {
                currentContext = res.context;
                pageTitleText.innerText = currentContext.title || currentContext.url || "Active Web Page";

                if (!currentContext.title && !currentContext.text && !currentContext.url) {
                    showState("unsupported");
                    return;
                }
            } else {
                pageTitleText.innerText = "General Browsing Context";
            }

            // Fetch initial recommendations for current page context
            fetchSuggestions();
        });
    }

    // Search Box Event Listeners
    searchBtn.addEventListener("click", () => {
        const query = searchInput.value.trim();
        if (query) fetchSuggestions(query);
    });

    searchInput.addEventListener("keypress", (e) => {
        if (e.key === "Enter") {
            const query = searchInput.value.trim();
            if (query) fetchSuggestions(query);
        }
    });

    // Feedback Event Listeners
    function handleFeedback(feedbackType, clickedBtn, otherBtn) {
        if (!currentFeaturedProductId) return;

        clickedBtn.classList.add("active");
        otherBtn.classList.remove("active");

        chrome.runtime.sendMessage({
            type: "SUBMIT_FEEDBACK",
            payload: {
                product_id: currentFeaturedProductId,
                feedback_type: feedbackType,
                query: searchInput.value || currentContext?.title || ""
            }
        });
    }

    thumbsUpBtn.addEventListener("click", () => handleFeedback("useful", thumbsUpBtn, thumbsDownBtn));
    thumbsDownBtn.addEventListener("click", () => handleFeedback("not_useful", thumbsDownBtn, thumbsUpBtn));

    // Retry Button
    retryBtn.addEventListener("click", () => init());

    // Start Initialization
    init();
});
