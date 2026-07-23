document.addEventListener("DOMContentLoaded", function () {
  const currentTheme = localStorage.getItem("theme") || "light";
  if (currentTheme === "dark") {
    document.documentElement.setAttribute("data-theme", "dark");
    const themeIcon = document.getElementById("themeIcon");
    if (themeIcon) {
      themeIcon.classList.remove("fa-moon");
      themeIcon.classList.add("fa-sun");
    }
  }

  const themeBtn = document.getElementById("darkToggleBtn");
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      const newTheme = isDark ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", newTheme);
      localStorage.setItem("theme", newTheme);

      const themeIcon = document.getElementById("themeIcon");
      if (themeIcon) {
        if (newTheme === "dark") {
          themeIcon.classList.remove("fa-moon");
          themeIcon.classList.add("fa-sun");
        } else {
          themeIcon.classList.remove("fa-sun");
          themeIcon.classList.add("fa-moon");
        }
      }
    });
  }

  const sidebarToggle = document.getElementById("sidebarToggleBtn");
  const sidebar = document.getElementById("sidebar");
  if (sidebarToggle && sidebar) {
    sidebarToggle.addEventListener("click", function () {
      sidebar.classList.toggle("show");
    });
  }

  const refreshBtn = document.getElementById("refreshBtn");
  if (refreshBtn) {
    refreshBtn.addEventListener("click", function () {
      location.reload();
    });
  }
});

function showLoading(text) {
  const overlay = document.getElementById("loadingOverlay");
  const loadingText = document.getElementById("loadingText");
  if (overlay) {
    if (loadingText && text) {
      loadingText.textContent = text;
    }
    overlay.style.display = "flex";
  }
}

function hideLoading() {
  const overlay = document.getElementById("loadingOverlay");
  if (overlay) {
    overlay.style.display = "none";
  }
}

function confirmAction(title, text, confirmText, callback) {
  Swal.fire({
    title: title,
    text: text,
    icon: "question",
    showCancelButton: true,
    confirmColor: "#06B6D4",
    cancelColor: "#64748B",
    confirmButtonText: confirmText,
    cancelButtonText: "Batal"
  }).then((result) => {
    if (result.isConfirmed) {
      callback();
    }
  });
}

function initDataTable(tableId) {
  const el = document.getElementById(tableId);
  if (el && typeof $ !== "undefined" && $.fn.DataTable) {
    $(`#${tableId}`).DataTable({
      responsive: true,
      pageLength: 10,
      lengthMenu: [10, 25, 50, 100],
      language: {
        search: "Cari:",
        lengthMenu: "Tampilkan _MENU_ data per halaman",
        info: "Menampilkan _START_ sampai _END_ dari _TOTAL_ data",
        infoEmpty: "Menampilkan 0 sampai 0 dari 0 data",
        infoFiltered: "(disaring dari _MAX_ total data)",
        paginate: {
          first: "Awal",
          last: "Akhir",
          next: ">>",
          previous: "<<"
        },
        zeroRecords: "Tidak ada data yang ditemukan"
      }
    });
  }
}
