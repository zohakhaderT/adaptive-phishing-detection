import type { Config } from "tailwindcss";
export default {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: { extend: { colors: {
    ink: "#0E1318", panel: "#151C23", line: "#26313B", bone: "#E6E9EC", muted: "#8B98A5",
    drift: "#E8A33D", stable: "#3FB6A8", threat: "#E5614F" },
    fontFamily: { sans: ["var(--font-sans)", "system-ui", "sans-serif"] } } },
} satisfies Config;
