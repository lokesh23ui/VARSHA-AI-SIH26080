import React from 'react';
import {
  Activity,
  BarChart3,
  Bot,
  CloudRain,
  Cpu,
  Database,
  Gauge,
  LayoutDashboard,
  MapPin,
  Settings,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import type { NavPage } from '../types/rainfall';

interface SidebarProps {
  activePage: NavPage;
  onSelectPage: (page: NavPage) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  isSimulated: boolean;
}

const NAV_ITEMS: Array<{ id: NavPage; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'live', label: 'Live Rainfall Intelligence', icon: CloudRain },
  { id: 'regimes', label: 'Weather Regime Analysis', icon: Activity },
  { id: 'correction', label: 'AI Correction Engine', icon: SlidersHorizontal },
  { id: 'probability', label: 'Probability Forecasts', icon: Gauge },
  { id: 'map', label: 'District Risk Map', icon: MapPin },
  { id: 'agents', label: 'Agent Command Centre', icon: Bot },
  { id: 'verification', label: 'Model Verification', icon: BarChart3 },
  { id: 'datasets', label: 'Dataset Management', icon: Database },
  { id: 'settings', label: 'System Settings', icon: Settings },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activePage,
  onSelectPage,
  mobileOpen,
  onCloseMobile,
  isSimulated,
}) => {
  const content = (
    <div className="flex h-full flex-col bg-white border-r border-slate-200">
      <div className="flex items-center justify-between px-5 py-4 border-b border-slate-200">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#0F3D73] text-white">
            <Cpu className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-slate-900">RAINFALL PPS</div>
            <div className="text-[11px] font-medium text-cyan-700">VARSHA AI • SIH26080</div>
          </div>
        </div>
        <button
          onClick={onCloseMobile}
          className="lg:hidden rounded-md p-1 text-slate-500 hover:bg-slate-100"
          aria-label="Close navigation"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <div className="px-4 pt-3 pb-2">
        <div className="rounded-md border border-cyan-200 bg-cyan-50/70 px-3 py-2 text-[11px] text-cyan-900">
          <div className="font-semibold">MoES Smart Automation</div>
          <div className="text-cyan-800/90 mt-0.5">
            {isSimulated ? 'Mode: SIMULATED Demo Data' : 'Mode: Uploaded User Dataset'}
          </div>
        </div>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 py-2 space-y-0.5">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              id={`nav-${item.id}`}
              onClick={() => {
                onSelectPage(item.id);
                onCloseMobile();
              }}
              className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-left text-[13px] font-medium transition-colors ${
                active
                  ? 'bg-[#0F3D73] text-white shadow-xs'
                  : 'text-slate-700 hover:bg-slate-100 hover:text-slate-900'
              }`}
            >
              <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-cyan-200' : 'text-slate-500'}`} />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="border-t border-slate-200 px-4 py-3 text-[11px] text-slate-500 leading-relaxed">
        <div className="font-semibold text-slate-700">Decision-Support Notice</div>
        Experimental AI post-processing research prototype. Not an official IMD operational warning.
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:block lg:w-64 lg:shrink-0 h-screen sticky top-0">{content}</aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-slate-900/40" onClick={onCloseMobile} />
          <div className="relative z-10 w-68 max-w-[82vw] h-full">{content}</div>
        </div>
      )}
    </>
  );
};
