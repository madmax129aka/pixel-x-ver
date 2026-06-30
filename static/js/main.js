// ===== File Upload Interactions =====
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const fileName = document.getElementById('file-name');
const analyzeBtn = document.getElementById('analyze-btn');

// Click to open file dialog
dropZone.addEventListener('click', () => {
    fileInput.click();
});

// File selected via dialog
fileInput.addEventListener('change', (e) => {
    handleFile(e.target.files[0]);
});

// Drag & drop events
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        fileInput.files = e.dataTransfer.files;
        handleFile(file);
    }
});

function handleFile(file) {
    if (file) {
        fileName.textContent = `Selected: ${file.name}`;
        analyzeBtn.disabled = false;
        analyzeBtn.style.opacity = '1';
    }
}

// ===== Smooth scroll to results if present =====
document.addEventListener('DOMContentLoaded', () => {
    const results = document.getElementById('results');
    if (results) {
        setTimeout(() => {
            results.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }, 300);
    }
});
