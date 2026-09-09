/**
 * Smart Suggestions AI - Content Script
 * Layered context extraction (JSON-LD, Open Graph, DOM Adapters, Generic Fallback)
 */

(function () {
    // Avoid double injection
    if (window.__SMART_SUGGESTIONS_CONTENT_SCRIPT_LOADED__) return;
    window.__SMART_SUGGESTIONS_CONTENT_SCRIPT_LOADED__ = true;

    /**
     * Extracts structured product data from JSON-LD scripts
     */
    function extractJsonLd() {
        try {
            const scripts = document.querySelectorAll('script[type="application/ld+json"]');
            for (const script of scripts) {
                if (!script.textContent) continue;
                const data = JSON.parse(script.textContent);
                const items = Array.isArray(data) ? data : [data];

                for (const item of items) {
                    if (item && (item["@type"] === "Product" || item["@type"] === "http://schema.org/Product")) {
                        return {
                            name: item.name || "",
                            description: item.description || "",
                            brand: item.brand?.name || item.brand || "",
                            price: item.offers?.price || item.offers?.lowPrice || null,
                            rating: item.aggregateRating?.ratingValue || null,
                            category: item.category || ""
                        };
                    }
                }
            }
        } catch (e) {
            console.debug("[SmartSuggestions] JSON-LD parse error:", e);
        }
        return null;
    }

    /**
     * Extracts metadata from OpenGraph and standard Meta tags
     */
    function extractMetaTags() {
        const getMeta = (propOrName) => {
            const el = document.querySelector(`meta[property="${propOrName}"], meta[name="${propOrName}"]`);
            return el ? el.getAttribute("content") : null;
        };

        return {
            ogTitle: getMeta("og:title"),
            ogDescription: getMeta("og:description"),
            metaDescription: getMeta("description"),
            ogPrice: getMeta("product:price:amount") || getMeta("og:price:amount"),
            ogCurrency: getMeta("product:price:currency") || getMeta("og:price:currency")
        };
    }

    /**
     * E-Commerce Site Adapters (Amazon, Flipkart)
     */
    function extractSiteSpecificData() {
        const host = window.location.hostname;

        // Amazon Adapter
        if (host.includes("amazon.")) {
            const titleEl = document.getElementById("productTitle");
            const priceEl = document.querySelector(".a-price .a-offscreen") || document.getElementById("priceblock_ourprice");
            const ratingEl = document.querySelector("#acrPopover .a-size-base") || document.querySelector(".a-icon-star .a-icon-alt");
            const bulletsEl = document.getElementById("feature-bullets");

            return {
                name: titleEl ? titleEl.innerText.trim() : "",
                price: priceEl ? priceEl.innerText.trim() : null,
                rating: ratingEl ? ratingEl.innerText.trim() : null,
                description: bulletsEl ? bulletsEl.innerText.replace(/\s+/g, " ").trim().slice(0, 300) : ""
            };
        }

        // Flipkart Adapter
        if (host.includes("flipkart.")) {
            const titleEl = document.querySelector(".B_NuB2") || document.querySelector("span.VU-VGd");
            const priceEl = document.querySelector("._30jeq3") || document.querySelector("div.Nx9bqj");
            const ratingEl = document.querySelector("._3LWZlK") || document.querySelector("div.XD017e");

            return {
                name: titleEl ? titleEl.innerText.trim() : "",
                price: priceEl ? priceEl.innerText.trim() : null,
                rating: ratingEl ? ratingEl.innerText.trim() : null,
                description: ""
            };
        }

        return null;
    }

    /**
     * Main context extraction function combining layer signals
     */
    function extractPageContext() {
        const jsonLd = extractJsonLd();
        const meta = extractMetaTags();
        const siteSpecific = extractSiteSpecificData();

        // Title resolution
        const title = (
            siteSpecific?.name ||
            jsonLd?.name ||
            meta.ogTitle ||
            document.title ||
            ""
        ).replace(/\s+/g, " ").trim();

        // Description resolution
        const description = (
            siteSpecific?.description ||
            jsonLd?.description ||
            meta.ogDescription ||
            meta.metaDescription ||
            ""
        ).replace(/\s+/g, " ").trim().slice(0, 400);

        // Heading fallback
        const mainH1 = document.querySelector("h1")?.innerText?.trim() || "";

        // Visible text snippet fallback (excluding navigation, scripts, footer)
        let visibleSnippet = "";
        const paragraph = document.querySelector("main p, article p, #productDescription, .description");
        if (paragraph) {
            visibleSnippet = paragraph.innerText.replace(/\s+/g, " ").trim().slice(0, 200);
        }

        return {
            url: window.location.href,
            title: title,
            description: description,
            h1: mainH1,
            text: visibleSnippet || description || title,
            product: {
                name: siteSpecific?.name || jsonLd?.name || title,
                description: description,
                price: siteSpecific?.price || jsonLd?.price || meta.ogPrice || null,
                rating: siteSpecific?.rating || jsonLd?.rating || null,
                category: jsonLd?.category || ""
            }
        };
    }

    // Message Listener from Extension Background Worker / Popup
    chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
        if (request.type === "GET_PAGE_CONTEXT") {
            const context = extractPageContext();
            sendResponse({ success: true, context: context });
        }
        return true;
    });

})();
