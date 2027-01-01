import { useEffect, useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { Menu, Shield, X } from "lucide-react";
import { HomePage } from "@/pages/Home";
import { PlaygroundPage } from "@/pages/Playground";
import { DashboardPage } from "@/pages/Dashboard";
import { AuditLogPage } from "@/pages/AuditLog";
import { DocumentScanPage } from "@/pages/DocumentScan";
import { PoliciesPage } from "@/pages/Policies";

export type PageKey = "home" | "playground" | "documents" | "dashboard" | "audit" | "policies";

const NAV_ITEMS: { key: PageKey; label: string }[] = [
  { key: "home", label: "Home" },
  { key: "playground", label: "Playground" },
  { key: "documents", label: "Document Scan" },
  { key: "dashboard", label: "Dashboard" },
  { key: "audit", label: "Audit Log" },
  { key: "policies", label: "Policies" },
];

export default function App() {
  const [page, setPage] = useState<PageKey>("home");
  const [mobileOpen, setMobileOpen] = useState(false);

  // Force the dark command-centre theme for the redesign.
  useEffect(() => {
    document.documentElement.classList.add("dark");
  }, []);

  function navigate(next: PageKey) {
    setPage(next);
    setMobileOpen(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  return (
    <MotionConfig reducedMotion="user">
      <div className="relative min-h-screen bg-[#040812] text-slate-100 command-grid">
        {/* Soft ambient cyan glows */}
        <div
          aria-hidden="true"
          className="pointer-events-none fixed inset-0 overflow-hidden"
        >
          <div className="absolute -top-40 left-1/2 h-[520px] w-[900px] -translate-x-1/2 rounded-full bg-cyan-500/[0.08] blur-[120px]" />
          <div className="absolute bottom-0 right-0 h-[360px] w-[520px] rounded-full bg-cyan-400/[0.05] blur-[120px]" />
        </div>

        {/* Floating translucent top command bar (no plain sidebar!) */}
        <header className="sticky top-0 z-40 border-b border-slate-800/70 bg-[#040812]/80 backdrop-blur-xl">
          <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
            <button
              type="button"
              onClick={() => navigate("home")}
              className="flex items-center gap-2.5 text-left transition hover:opacity-90 cursor-pointer"
              aria-label="PromptSentinel Home"
            >
              <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-400/40 bg-cyan-500/10 text-cyan-300 shadow-[0_0_18px_rgba(34,211,238,0.2)]">
                <Shield className="h-5 w-5" />
              </span>
              <span className="flex flex-col leading-tight">
                <span className="text-sm font-bold tracking-wide text-slate-100">
                  Prompt<span className="text-cyan-300">Sentinel</span>
                </span>
                <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-slate-400">
                  Command Centre · v5
                </span>
              </span>
            </button>

            {/* Desktop Nav */}
            <nav aria-label="Primary" className="hidden items-center gap-1 md:flex">
              {NAV_ITEMS.map((item) => {
                const active = page === item.key;
                return (
                  <button
                    key={item.key}
                    type="button"
                    onClick={() => navigate(item.key)}
                    aria-current={active ? "page" : undefined}
                    className={`relative rounded-lg px-3.5 py-2 text-sm font-medium transition cursor-pointer ${
                      active
                        ? "text-cyan-200"
                        : "text-slate-400 hover:text-slate-100"
                    }`}
                  >
                    {active && (
                      <motion.span
                        layoutId="nav-pill"
                        transition={{ type: "spring", stiffness: 380, damping: 32 }}
                        className="absolute inset-0 -z-10 rounded-lg border border-cyan-400/35 bg-cyan-500/10"
                      />
                    )}
                    {item.label}
                  </button>
                );
              })}
            </nav>

            {/* Desktop Quick CTA */}
            <div className="hidden md:flex items-center gap-3">
              <button
                type="button"
                onClick={() => navigate("playground")}
                className="rounded-lg border border-cyan-400/45 bg-cyan-400/10 px-4 py-1.5 text-xs font-semibold tracking-wide text-cyan-200 transition hover:bg-cyan-400/20 hover:shadow-[0_0_24px_rgba(34,211,238,0.28)] cursor-pointer"
              >
                Try to break it
              </button>
            </div>

            {/* Mobile menu toggle */}
            <button
              type="button"
              onClick={() => setMobileOpen((o) => !o)}
              aria-expanded={mobileOpen}
              aria-controls="mobile-nav"
              aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
              className="flex h-10 w-10 items-center justify-center rounded-lg border border-slate-800 text-slate-300 hover:border-cyan-400/40 hover:text-cyan-200 md:hidden cursor-pointer"
            >
              {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>

          {/* Mobile Drawer */}
          <AnimatePresence>
            {mobileOpen && (
              <motion.nav
                id="mobile-nav"
                aria-label="Mobile"
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={{ duration: 0.2 }}
                className="overflow-hidden border-t border-slate-800/80 bg-[#050a16]/95 px-4 py-3 md:hidden"
              >
                <div className="flex flex-col gap-1">
                  {NAV_ITEMS.map((item) => {
                    const active = page === item.key;
                    return (
                      <button
                        key={item.key}
                        type="button"
                        onClick={() => navigate(item.key)}
                        aria-current={active ? "page" : undefined}
                        className={`rounded-lg px-3 py-2.5 text-left text-sm font-medium transition cursor-pointer ${
                          active
                            ? "border border-cyan-400/35 bg-cyan-500/10 text-cyan-200"
                            : "text-slate-300 hover:bg-slate-900"
                        }`}
                      >
                        {item.label}
                      </button>
                    );
                  })}
                </div>
              </motion.nav>
            )}
          </AnimatePresence>
        </header>

        {/* Main Viewport */}
        <main className="relative z-10">
          <AnimatePresence mode="wait">
            <motion.div
              key={page}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.22 }}
              className={
                page === "home"
                  ? "w-full"
                  : "mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8"
              }
            >
              {page === "home" && <HomePage onNavigate={navigate} />}
              {page === "playground" && <PlaygroundPage />}
              {page === "documents" && <DocumentScanPage />}
              {page === "dashboard" && <DashboardPage />}
              {page === "audit" && <AuditLogPage />}
              {page === "policies" && <PoliciesPage />}
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
    </MotionConfig>
  );
}
