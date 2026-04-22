const datasetFileInput = document.getElementById("datasetFile");
const uploadButton = document.getElementById("uploadButton");
const progressWrapper = document.getElementById("progressWrapper");
const progressFill = document.getElementById("progressFill");
const messageArea = document.getElementById("messageArea");
const uploadSection = document.getElementById("uploadSection");
const dashboardSection = document.getElementById("dashboardSection");
const ctaButton = document.getElementById("ctaButton");
const curiosityButton = document.getElementById("curiosityButton");
const questionButtons = document.querySelectorAll(".question-button");

let uploadProgress = 0;
let uploadInterval = null;

function setMessage(text, isSuccess = false) {
  messageArea.textContent = text;
  messageArea.style.color = isSuccess ? "#1776aa" : "#58748f";
}

function isValidFile(file) {
  if (!file) {
    return false;
  }

  const allowedExtensions = [".csv", ".xlsx"];
  const fileName = file.name.toLowerCase();
  return allowedExtensions.some((extension) => fileName.endsWith(extension));
}

function resetProgress() {
  uploadProgress = 0;
  progressFill.style.width = "0%";
  progressFill.textContent = "0%";
}

function showDashboard() {
  uploadSection.classList.add("hidden");
  dashboardSection.classList.remove("hidden");
  dashboardSection.classList.add("fade-in");
}

function simulateUpload() {
  progressWrapper.classList.remove("hidden");
  uploadButton.disabled = true;
  setMessage("Uploading dataset...");
  resetProgress();

  uploadInterval = setInterval(() => {
    uploadProgress += 5;
    progressFill.style.width = `${uploadProgress}%`;
    progressFill.textContent = `${uploadProgress}%`;

    if (uploadProgress >= 100) {
      clearInterval(uploadInterval);
      uploadInterval = null;
      setMessage("Dataset uploaded successfully. 768 rows, 9 columns", true);

      setTimeout(() => {
        showDashboard();
      }, 1000);
    }
  }, 120);
}

uploadButton.addEventListener("click", () => {
  const selectedFile = datasetFileInput.files[0];

  if (!selectedFile) {
    setMessage("Please select a file first");
    return;
  }

  if (!isValidFile(selectedFile)) {
    setMessage("Please choose a CSV or XLSX file");
    return;
  }

  if (uploadInterval) {
    clearInterval(uploadInterval);
  }

  simulateUpload();
});

questionButtons.forEach((button) => {
  button.addEventListener("click", () => {
    button.classList.add("active-question");
    setMessage(`Selected question: "${button.textContent}"`);

    setTimeout(() => {
      button.classList.remove("active-question");
    }, 200);
  });
});

ctaButton.addEventListener("click", () => {
  alert("Chat functionality will be added in a later phase.");
});

curiosityButton.addEventListener("click", () => {
  alert("Chat functionality will be added in a later phase.");
});
