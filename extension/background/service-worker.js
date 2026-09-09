import { getRecommendations, submitFeedback } from "../utils/api.js";
import { getCachedRecommendations, setCachedRecommendations, getSessionId } from "../utils/storage.js";

console.log("[SmartSuggestions] Background Service Worker initialized.");

/**
 * Message Handler
 */
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (message.type === "REQUEST_RECOMMENDATIONS") {
        handleRecommendationRequest(message.payload)
            .then(res => sendResponse(res))
            .catch(err => sendResponse({
                success: false,
                error: { code: "SERVICE_WORKER_ERROR", message: err.message }
            }));
        return true; // Keep response channel open for async response
    }

    if (message.type === "SUBMIT_FEEDBACK") {
        submitFeedback(message.payload)
            .then(res => sendResponse(res))
            .catch(err => sendResponse({ success: false, error: err.message }));
        return true;
    }

    if (message.type === "EXTRACT_PAGE_CONTEXT") {
        getActiveTabContext()
            .then(ctx => sendResponse({ success: true, context: ctx }))
            .catch(err => sendResponse({ success: false, error: err.message }));
        return true;
    }
});

/**
 * Executes recommendation pipeline
 */
async function handleRecommendationRequest(payload = {}) {
    const customQuery = payload.query || "";
    const activeContext = payload.page_context || await getActiveTabContext();

    const pageUrl = activeContext?.url || "";
    const sessionId = await getSessionId();

    // Check cache if no explicit manual search query
    if (!customQuery && pageUrl) {
        const cachedData = await getCachedRecommendations(pageUrl);
        if (cachedData) {
            console.log("[SmartSuggestions] Returning cached recommendations for:", pageUrl);
            return cachedData;
        }
    }

    const apiPayload = {
        query: customQuery,
        page_context: activeContext,
        user_context: {
            session_id: sessionId,
            preferences: []
        },
        top_k: payload.top_k || 5
    };

    const response = await getRecommendations(apiPayload);

    if (response.success && !customQuery && pageUrl) {
        await setCachedRecommendations(pageUrl, response);
    }

    return response;
}

/**
 * Helper to query active tab and execute content script context extraction
 */
async function getActiveTabContext() {
    try {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!tab || !tab.id) return null;

        // Skip chrome:// or chrome-extension:// restricted URLs
        if (tab.url?.startsWith("chrome://") || tab.url?.startsWith("edge://") || tab.url?.startsWith("about:")) {
            return {
                url: tab.url,
                title: tab.title || "Browser System Page",
                text: "",
                product: null
            };
        }

        // Send message to content script
        const response = await chrome.tabs.sendMessage(tab.id, { type: "GET_PAGE_CONTEXT" }).catch(() => null);
        if (response && response.success) {
            return response.context;
        }

        // Fallback tab info if content script didn't answer
        return {
            url: tab.url,
            title: tab.title || "",
            text: tab.title || "",
            product: null
        };
    } catch (err) {
        console.warn("[SmartSuggestions] Context extraction fallback:", err);
        return null;
    }
}
