import "@testing-library/jest-dom/vitest";

// Stub URL.createObjectURL / revokeObjectURL in jsdom
if (!globalThis.URL.createObjectURL) {
  globalThis.URL.createObjectURL = () => "blob:mock-preview";
}
if (!globalThis.URL.revokeObjectURL) {
  globalThis.URL.revokeObjectURL = () => {};
}
