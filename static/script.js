// Global variables
let selectedFiles = [];
let isProcessing = false;

// DOM elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const detectBtn = document.getElementById('detectBtn');
const clearBtn = document.getElementById('clearBtn');
const thresholdSlider = document.getElementById('threshold');
const thresholdValue = document.getElementById('thresholdValue');
const resultsSection = document.getElementById('resultsSection');
const resultsContainer = document.getElementById('resultsContainer');
const loadingSection = document.getElementById('loadingSection');

// Initialize the app
document.addEventListener('DOMContentLoaded', function() {
    initializeEventListeners();
    updateThresholdDisplay();
});

// Event listeners
function initializeEventListeners() {
    // File input change
    fileInput.addEventListener('change', handleFileSelect);
    
    // Drag and drop
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', handleDrop);
    uploadArea.addEventListener('click', () => fileInput.click());
    
    // Threshold slider
    thresholdSlider.addEventListener('input', updateThresholdDisplay);
    
    // Buttons
    detectBtn.addEventListener('click', detectTextBubbles);
    clearBtn.addEventListener('click', clearAll);
}

// File handling
function handleFileSelect(event) {
    const files = Array.from(event.target.files);
    addFiles(files);
}

function handleDragOver(event) {
    event.preventDefault();
    uploadArea.classList.add('dragover');
}

function handleDragLeave(event) {
    event.preventDefault();
    uploadArea.classList.remove('dragover');
}

function handleDrop(event) {
    event.preventDefault();
    uploadArea.classList.remove('dragover');
    const files = Array.from(event.dataTransfer.files);
    addFiles(files);
}

function addFiles(files) {
    const imageFiles = files.filter(file => file.type.startsWith('image/'));
    
    if (imageFiles.length === 0) {
        showNotification('Please select only image files.', 'error');
        return;
    }
    
    selectedFiles = [...selectedFiles, ...imageFiles];
    updateUI();
    showNotification(`Added ${imageFiles.length} image(s). Total: ${selectedFiles.length}`, 'success');
}

// UI updates
function updateUI() {
    if (selectedFiles.length > 0) {
        detectBtn.disabled = false;
        uploadArea.innerHTML = `
            <div class="upload-content">
                <i class="fas fa-check-circle upload-icon" style="color: #28a745;"></i>
                <h3>${selectedFiles.length} image(s) selected</h3>
                <p>Ready to detect text bubbles</p>
                <button class="upload-btn" onclick="document.getElementById('fileInput').click()">
                    <i class="fas fa-plus"></i> Add More Images
                </button>
            </div>
        `;
    } else {
        detectBtn.disabled = true;
        uploadArea.innerHTML = `
            <div class="upload-content">
                <i class="fas fa-cloud-upload-alt upload-icon"></i>
                <h3>Drop images here or click to browse</h3>
                <p>Supports JPG, PNG, and other image formats</p>
                <button class="upload-btn" onclick="document.getElementById('fileInput').click()">
                    <i class="fas fa-plus"></i> Choose Images
                </button>
            </div>
        `;
    }
}

function updateThresholdDisplay() {
    thresholdValue.textContent = thresholdSlider.value;
}

// Detection function
async function detectTextBubbles() {
    if (selectedFiles.length === 0 || isProcessing) return;
    
    isProcessing = true;
    showLoading(true);
    resultsSection.style.display = 'none';
    
    try {
        const threshold = parseFloat(thresholdSlider.value);
        const results = await processImages(selectedFiles, threshold);
        displayResults(results);
        showNotification('Detection completed successfully!', 'success');
    } catch (error) {
        console.error('Detection error:', error);
        showNotification('Detection failed. Please try again.', 'error');
    } finally {
        isProcessing = false;
        showLoading(false);
    }
}

async function processImages(files, threshold) {
    const formData = new FormData();
    
    // Add files to form data
    files.forEach(file => {
        formData.append('files', file);
    });
    
    // Add threshold parameter
    formData.append('threshold', threshold);
    
    const response = await fetch('/predict', {
        method: 'POST',
        body: formData
    });
    
    if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`HTTP ${response.status}: ${errorText}`);
    }
    
    return await response.json();
}

function displayResults(results) {
    resultsContainer.innerHTML = '';
    
    results.forEach((result, index) => {
        const resultItem = createResultItem(result, selectedFiles[index]);
        resultsContainer.appendChild(resultItem);
    });
    
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

function createResultItem(result, file) {
    const resultDiv = document.createElement('div');
    resultDiv.className = 'result-item';
    
    // Create image preview
    const img = document.createElement('img');
    img.className = 'result-image';
    img.src = URL.createObjectURL(file);
    img.alt = result.filename;
    
    // Create result info
    const infoDiv = document.createElement('div');
    infoDiv.className = 'result-info';
    
    const title = document.createElement('h3');
    title.textContent = result.filename;
    
    const stats = document.createElement('div');
    stats.className = 'result-stats';
    stats.innerHTML = `
        <span>Size: ${result.width} × ${result.height}</span>
        <span>Detections: ${result.boxes.length}</span>
    `;
    
    infoDiv.appendChild(title);
    infoDiv.appendChild(stats);
    
    // Create detections list
    const detectionsList = document.createElement('ul');
    detectionsList.className = 'detections-list';
    
    if (result.boxes.length === 0) {
        const noDetection = document.createElement('li');
        noDetection.className = 'detection-item';
        noDetection.innerHTML = '<em>No text bubbles detected</em>';
        detectionsList.appendChild(noDetection);
    } else {
        result.boxes.forEach(box => {
            const detectionItem = document.createElement('li');
            detectionItem.className = 'detection-item';
            detectionItem.innerHTML = `
                <span class="detection-label">${box.label}</span>
                <span class="detection-confidence">${(box.score * 100).toFixed(1)}%</span>
            `;
            detectionsList.appendChild(detectionItem);
        });
    }
    
    resultDiv.appendChild(img);
    resultDiv.appendChild(infoDiv);
    resultDiv.appendChild(detectionsList);
    
    return resultDiv;
}

// Utility functions
function clearAll() {
    selectedFiles = [];
    fileInput.value = '';
    updateUI();
    resultsSection.style.display = 'none';
    resultsContainer.innerHTML = '';
    showNotification('All data cleared.', 'success');
}

function showLoading(show) {
    loadingSection.style.display = show ? 'block' : 'none';
    detectBtn.disabled = show;
    
    if (show) {
        uploadArea.classList.add('uploading');
    } else {
        uploadArea.classList.remove('uploading');
    }
}

function showNotification(message, type = 'info') {
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `notification ${type}`;
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 15px 20px;
        border-radius: 8px;
        color: white;
        font-weight: bold;
        z-index: 1000;
        animation: slideIn 0.3s ease;
        max-width: 300px;
    `;
    
    // Set background color based on type
    const colors = {
        success: '#28a745',
        error: '#dc3545',
        info: '#17a2b8'
    };
    notification.style.backgroundColor = colors[type] || colors.info;
    
    notification.textContent = message;
    
    // Add to page
    document.body.appendChild(notification);
    
    // Remove after 3 seconds
    setTimeout(() => {
        notification.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => {
            if (notification.parentNode) {
                notification.parentNode.removeChild(notification);
            }
        }, 300);
    }, 3000);
}

// Add CSS for notifications
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from { transform: translateX(100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    
    @keyframes slideOut {
        from { transform: translateX(0); opacity: 1; }
        to { transform: translateX(100%); opacity: 0; }
    }
`;
document.head.appendChild(style);

