/* ========================================
   DOM ELEMENTS
   ======================================== */

const landingPage = document.getElementById('landingPage');
const resultsPage = document.getElementById('resultsPage');
const productModal = document.getElementById('productModal');

const searchInput = document.getElementById('searchInput');
const searchBtn = document.getElementById('searchBtn');
const searchInputResults = document.getElementById('searchInputResults');

const resultsList = document.getElementById('resultsList');
const modalClose = document.querySelector('.modal-close');

/* ========================================
   STATE MANAGEMENT
   ======================================== */

let currentResults = [];
let currentCarouselIndex = 0;

/* ========================================
   EVENT LISTENERS
   ======================================== */

// Landing page search
searchBtn.addEventListener('click', handleSearch);
searchInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') handleSearch();
});

// Results page search
searchInputResults.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        const query = searchInputResults.value;
        if (query) {
            searchInput.value = query;
            handleSearch();
        }
    }
});

// Modal close
modalClose.addEventListener('click', closeModal);
productModal.addEventListener('click', (e) => {
    if (e.target === productModal) closeModal();
});

// Carousel buttons (in modal)
document.querySelector('.carousel-btn-left')?.addEventListener('click', () => {
    currentCarouselIndex = Math.max(0, currentCarouselIndex - 1);
    updateCarouselVisuals();
});

document.querySelector('.carousel-btn-right')?.addEventListener('click', () => {
    currentCarouselIndex = Math.min(2, currentCarouselIndex + 1);
    updateCarouselVisuals();
});

/* ========================================
   SEARCH HANDLER
   ======================================== */

async function handleSearch() {
    const query = searchInput.value.trim();

    if (!query) {
        alert('Please enter a search query');
        return;
    }

    try {
        // Disable buttons while searching
        searchBtn.disabled = true;
        searchBtn.textContent = '⏳';

        const response = await fetch('http://localhost:5000/search', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ query })
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();

        if (data.success && data.results) {
            currentResults = data.results;
            displayResults(data.results);
            showResultsPage();
        } else {
            throw new Error(data.message || 'No results found');
        }
    } catch (error) {
        console.error('Search error:', error);
        alert('Error during search: ' + error.message);
    } finally {
        searchBtn.disabled = false;
        searchBtn.textContent = '🔍';
    }
}

/* ========================================
   DISPLAY RESULTS
   ======================================== */

function displayResults(results) {
    resultsList.innerHTML = '';

    if (!results || results.length === 0) {
        resultsList.innerHTML = '<p style="color: var(--text-secondary); text-align: center;">No results found</p>';
        return;
    }

    results.forEach((product) => {
        const card = createResultCard(product);
        resultsList.appendChild(card);
    });
}

function createResultCard(product) {
    const card = document.createElement('div');
    card.className = 'result-card';

    // Format values
    const rating = (parseFloat(product.average_rating) || 0).toFixed(2);
    const sentiment = (parseFloat(product.final_sentiment) || 0).toFixed(2);
    const popularity = (parseFloat(product.normalized_popularity) || 0).toFixed(2);
    const helpful = (parseFloat(product.normalized_helpful_votes) || 0).toFixed(2);
    const verified = (parseFloat(product.verified_ratio) || 0).toFixed(2);
    const negative = (parseFloat(product.negative_ratio) || 0).toFixed(2);
    const score = (parseFloat(product.hybrid_score) || 0).toFixed(2);

    card.innerHTML = `
        <div class="product-image">
            🏷️
        </div>

        <div class="card-content">
            <div class="card-left">
                <div class="card-stats">
                    <div class="stat-item">
                        <div class="stat-name">Rating</div>
                        <div class="stat-value">${rating}</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-name">Sentiment</div>
                        <div class="stat-value">${sentiment}</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-name">Popularity</div>
                        <div class="stat-value">${popularity}</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-name">Helpful</div>
                        <div class="stat-value">${helpful}</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-name">Verified</div>
                        <div class="stat-value">${verified}</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-name">Negative</div>
                        <div class="stat-value">${negative}</div>
                    </div>
                </div>
            </div>

            <div class="card-info-box">
                <div class="product-name">${escapeHtml(product.title)}</div>
                <div class="product-meta">
                    Current Score: <span>${score}</span>
                </div>
                <div class="product-meta">
                    Review Count: <span>${product.review_count || 0}</span>
                </div>
                <div class="product-meta">
                    Sentiment: <span class="${parseFloat(product.final_sentiment) < 0.4 ? 'negative' : ''}">${sentiment}</span>
                </div>
                <button class="product-score-badge" data-product='${JSON.stringify(product).replace(/'/g, "&apos;")}'>
                    View Details
                </button>
            </div>
        </div>
    `;

    // Add click listener to View Details button
    card.querySelector('.product-score-badge').addEventListener('click', (e) => {
        const productData = JSON.parse(e.target.getAttribute('data-product'));
        openModal(productData);
    });

    // Also allow clicking the whole card
    card.addEventListener('click', (e) => {
        if (e.target.className !== 'product-score-badge') {
            const productData = currentResults.find(p => p.title === product.title);
            if (productData) openModal(productData);
        }
    });

    return card;
}

/* ========================================
   MODAL HANDLERS
   ======================================== */

function openModal(product) {
    currentCarouselIndex = 0;

    // Populate modal with product data
    document.getElementById('modalRating').textContent = (parseFloat(product.average_rating) || 0).toFixed(2);
    document.getElementById('modalSentiment').textContent = (parseFloat(product.final_sentiment) || 0).toFixed(2);
    document.getElementById('modalPopularity').textContent = (parseFloat(product.normalized_popularity) || 0).toFixed(2);
    document.getElementById('modalHelpful').textContent = (parseFloat(product.normalized_helpful_votes) || 0).toFixed(2);
    document.getElementById('modalVerified').textContent = (parseFloat(product.verified_ratio) || 0).toFixed(2);
    document.getElementById('modalNegative').textContent = (parseFloat(product.negative_ratio) || 0).toFixed(2);

    document.getElementById('modalTitle').textContent = escapeHtml(product.title);
    document.getElementById('modalDescription').textContent = `Review Count: ${product.review_count || 0} • ASIN: ${product.parent_asin || 'N/A'}`;
    document.getElementById('modalScore').textContent = (parseFloat(product.hybrid_score) || 0).toFixed(2);

    // Show modal
    productModal.classList.remove('hidden');
    document.body.style.overflow = 'hidden';

    updateCarouselVisuals();
}

function closeModal() {
    productModal.classList.add('hidden');
    document.body.style.overflow = 'auto';
}

function updateCarouselVisuals() {
    const images = ['🏷️', '📦', '⭐'];
    const placeholder = document.querySelector('.product-image-placeholder');
    
    if (placeholder) {
        placeholder.textContent = images[currentCarouselIndex] || '📦';
    }

    // Update button states
    const leftBtn = document.querySelector('.carousel-btn-left');
    const rightBtn = document.querySelector('.carousel-btn-right');

    if (leftBtn) leftBtn.style.opacity = currentCarouselIndex === 0 ? '0.5' : '1';
    if (rightBtn) rightBtn.style.opacity = currentCarouselIndex === 2 ? '0.5' : '1';
}

/* ========================================
   PAGE NAVIGATION
   ======================================== */

function showResultsPage() {
    landingPage.classList.add('hidden');
    resultsPage.classList.remove('hidden');
    searchInputResults.focus();
}

function showLandingPage() {
    landingPage.classList.remove('hidden');
    resultsPage.classList.add('hidden');
    productModal.classList.add('hidden');
    searchInput.focus();
}

/* ========================================
   UTILITY FUNCTIONS
   ======================================== */

function escapeHtml(text) {
    const map = {
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#039;'
    };
    return text.replace(/[&<>"']/g, m => map[m]);
}

/* ========================================
   BACK TO LANDING (Optional - add a button in UI to call this)
   ======================================== */

// Add a back button or allow ESC key to go back
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !productModal.classList.contains('hidden')) {
        closeModal();
    }
});

// Optional: Add a back navigation in results page
window.addEventListener('popstate', () => {
    if (!resultsPage.classList.contains('hidden')) {
        showLandingPage();
    }
});

/* ========================================
   INITIALIZATION
   ======================================== */

console.log('✨ AI Sight Search - Initialized');
