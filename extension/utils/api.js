/**
 * Centralized API Client for Smart Suggestions Backend
 */

const API_BASE_URL = "http://127.0.0.1:8000/api/v1";
const REQUEST_TIMEOUT_MS = 8000;

/**
 * Sends recommendation request to FastAPI server
 */
export async function getRecommendations(payload) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
        const response = await fetch(`${API_BASE_URL}/recommend`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload),
            signal: controller.signal
        });

        clearTimeout(timeoutId);

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            return {
                success: false,
                error: errorData.error || {
                    code: `HTTP_${response.status}`,
                    message: "Failed to fetch recommendations from server."
                }
            };
        }

        const data = await response.json();
        return data;

    } catch (err) {
        clearTimeout(timeoutId);
        if (err.name === "AbortError") {
            return {
                success: false,
                error: {
                    code: "TIMEOUT",
                    message: "Recommendation request timed out."
                }
            };
        }

        return {
            success: false,
            error: {
                code: "NETWORK_ERROR",
                message: "Backend server is unavailable. Please make sure the Python server is running."
            }
        };
    }
}

/**
 * Sends user feedback (thumbs up / thumbs down)
 */
export async function submitFeedback(feedbackPayload) {
    try {
        const response = await fetch(`${API_BASE_URL}/feedback`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(feedbackPayload)
        });
        return await response.json();
    } catch (err) {
        console.warn("[SmartSuggestions] Feedback error:", err);
        return { success: false, error: err.message };
    }
}
