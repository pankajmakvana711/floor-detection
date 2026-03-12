import React, { useState } from "react";

export default function ImageUpload() {
  const [preview, setPreview]       = useState(null);
  const [labeledImg, setLabeledImg] = useState(null);
  const [error, setError]           = useState("");
  const [loading, setLoading]       = useState(false);

  const handleFileChange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setPreview(URL.createObjectURL(file));
    setLabeledImg(null);
    setError("");
    setLoading(true);

    try {
      const formData = new FormData();
      formData.append("image", file);

      const res = await fetch("http://localhost:5000/upload", {
        method: "POST",
        body: formData,
      });

      // If JSON → it's an error response
      const contentType = res.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        const data = await res.json();
        setError(data.message);
      } else {
        // It's the labeled image blob
        const blob = await res.blob();
        setLabeledImg(URL.createObjectURL(blob));
      }
    } catch {
      setError("Failed to connect to server.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{
      minHeight: "100vh",
      background: "linear-gradient(135deg, #0a0f1e 0%, #0f172a 60%, #0d1117 100%)",
      display: "flex", alignItems: "flex-start", justifyContent: "center",
      padding: "40px 16px",
      fontFamily: "'Segoe UI', system-ui, sans-serif",
    }}>
      <div style={{ width: "100%", maxWidth: 600 }}>

        {/* Header */}
        <div style={{ textAlign: "center", marginBottom: 28 }}>
          <h1 style={{ fontSize: 26, fontWeight: 800, color: "#f1f5f9", margin: 0 }}>
            🏠 Room Structure Analyzer
          </h1>
          <p style={{ color: "#475569", fontSize: 13, marginTop: 6 }}>
            Upload a room photo — floor, walls & ceiling will be labeled
          </p>
        </div>

        {/* Upload zone */}
        <label style={{
          display: "block", border: "2px dashed #334155", borderRadius: 14,
          padding: "28px 20px", textAlign: "center", cursor: "pointer",
          background: "#0f172a", color: "#64748b", fontSize: 14, transition: "border-color 0.2s",
        }}
          onMouseEnter={(e) => (e.currentTarget.style.borderColor = "#3b82f6")}
          onMouseLeave={(e) => (e.currentTarget.style.borderColor = "#334155")}
        >
          <div style={{ fontSize: 32, marginBottom: 8 }}>📷</div>
          <div style={{ fontWeight: 600, color: "#94a3b8" }}>Click to upload room image</div>
          <div style={{ fontSize: 12, marginTop: 4 }}>JPG, PNG, WEBP supported</div>
          <input type="file" accept="image/*" style={{ display: "none" }} onChange={handleFileChange} />
        </label>

        {/* Loading */}
        {loading && (
          <div style={{
            marginTop: 16, background: "#1e293b", borderRadius: 10,
            padding: "14px 18px", color: "#60a5fa", fontSize: 13, textAlign: "center",
          }}>
            ⚙️ Analyzing and labeling room…
          </div>
        )}

        {/* Error */}
        {error && (
          <div style={{
            marginTop: 16, background: "#450a0a", border: "1px solid #7f1d1d",
            borderRadius: 10, padding: "12px 16px", color: "#fca5a5", fontSize: 13,
          }}>
            ❌ {error}
          </div>
        )}

        {/* Side-by-side images */}
        {(preview || labeledImg) && !loading && (
          <div style={{ marginTop: 20, display: "grid", gridTemplateColumns: labeledImg ? "1fr 1fr" : "1fr", gap: 12 }}>

            {preview && (
              <div>
                <div style={{ color: "#64748b", fontSize: 11, marginBottom: 6, textTransform: "uppercase", letterSpacing: 1 }}>
                  Original
                </div>
                <img src={preview} alt="original" style={{
                  width: "100%", borderRadius: 10, objectFit: "cover",
                  maxHeight: 340, border: "1px solid #1e293b",
                }} />
              </div>
            )}

            {labeledImg && (
              <div>
                <div style={{ color: "#64748b", fontSize: 11, marginBottom: 6, textTransform: "uppercase", letterSpacing: 1 }}>
                  Labeled
                </div>
                <img src={labeledImg} alt="labeled" style={{
                  width: "100%", borderRadius: 10, objectFit: "cover",
                  maxHeight: 340, border: "1px solid #334155",
                }} />
              </div>
            )}
          </div>
        )}

        {/* Legend */}
        {labeledImg && (
          <div style={{
            marginTop: 16, background: "#0f172a", border: "1px solid #1e293b",
            borderRadius: 12, padding: "14px 16px",
            display: "flex", flexWrap: "wrap", gap: 10, justifyContent: "center",
          }}>
            {[
              { label: "Floor",      color: "#f59e0b" },
              { label: "Ceiling",    color: "#60a5fa" },
              { label: "Left Wall",  color: "#a78bfa" },
              { label: "Right Wall", color: "#34d399" },
              { label: "Front Wall", color: "#f87171" },
            ].map(({ label, color }) => (
              <div key={label} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
                <div style={{ width: 12, height: 12, borderRadius: 3, background: color }} />
                <span style={{ color: "#94a3b8" }}>{label}</span>
              </div>
            ))}
          </div>
        )}

      </div>

      <style>{`
        @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.5} }
      `}</style>
    </div>
  );
}