/**
 * Chrome Storage Local Cache & State Manager
 */

const CACHE_TTL_MS = 5 * 60 * 1000; // 5 minutes cache

export async function getCachedRecommendations(url) {
    if (!url || !chrome.storage || !chrome.storage.local) return null;

    try {
        const cacheKey = `rec_cache_${url}`;
        const result = await chrome.storage.local.get(cacheKey);
        const cached = result[cacheKey];

        if (cached && (Date.now() - cached.timestamp < CACHE_TTL_MS)) {
            return cached.data;
        }
    } catch (e) {
        console.debug("[SmartSuggestions] Cache read error:", e);
    }

    return null;
}

export async function setCachedRecommendations(url, data) {
    if (!url || !chrome.storage || !chrome.storage.local) return;

    try {
        const cacheKey = `rec_cache_${url}`;
        await chrome.storage.local.set({
            [cacheKey]: {
                timestamp: Date.now(),
                data: data
            }
        });
    } catch (e) {
        console.debug("[SmartSuggestions] Cache write error:", e);
    }
}

export async function getSessionId() {
    if (!chrome.storage || !chrome.storage.local) return "anonymous-session";

    try {
        const res = await chrome.storage.local.get("session_id");
        if (res.session_id) return res.session_id;

        const newId = "session_" + Math.random().toString(36).substring(2, 11);
        await chrome.storage.local.set({ session_id: newId });
        return newId;
    } catch (e) {
        return "anonymous-session";
    }
}
