import React, { useState } from 'react';
import { useAlertStream } from './hooks/useAlertStream';
import { AlertQueue } from './components/AlertQueue';
import { RiskScoreChart } from './components/RiskScoreChart';
import { EntityDrilldown } from './components/EntityDrilldown';
import { Shield, ShieldAlert, Activity, RefreshCw, Radio, Layers, Server } from 'lucide-react';

export function App() {
  const { alerts, latestEvent, status, eventStats, reconnect } = useAlertStream();
  const [selectedEntity, setSelectedEntity] = useState(null);

  const getStatusBadge = () => {
    if (status === 'connected') {
      return (
        <span className="flex items-center space-x-1.5 bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 px-3 py-1 rounded-full text-xs font-mono font-medium">
          <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
          <span>LIVE STREAM CONNECTED</span>
        </span>
      );
    }
    if (status === 'reconnecting') {
      return (
        <span className="flex items-center space-x-1.5 bg-amber-500/10 text-amber-400 border border-amber-500/30 px-3 py-1 rounded-full text-xs font-mono font-medium">
          <RefreshCw className="w-3 h-3 animate-spin" />
          <span>RECONNECTING...</span>
        </span>
      );
    }
    return (
      <span className="flex items-center space-x-1.5 bg-red-500/10 text-red-400 border border-red-500/30 px-3 py-1 rounded-full text-xs font-mono font-medium">
        <span className="w-2 h-2 rounded-full bg-red-500" />
        <span>DISCONNECTED</span>
      </span>
    );
  };

  return (
    <div className="min-h-screen bg-[#0B0F19] text-gray-100 flex flex-col font-['Inter',sans-serif]">
      {/* Top Navbar */}
      <header className="bg-[#111827] border-b border-gray-800 px-6 py-3.5 sticky top-0 z-40 shadow-xl">
        <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center space-x-3">
            <div className="w-9 h-9 rounded-xl bg-blue-600/20 border border-blue-500/30 flex items-center justify-center shadow-inner">
              <Shield className="w-5 h-5 text-blue-400" />
            </div>
            <div>
              <h1 className="text-base font-bold text-gray-100 tracking-wide font-mono flex items-center gap-2">
                BEHAVIORAL ANOMALY DETECTION
                <span className="text-xs bg-blue-500/20 text-blue-400 px-2 py-0.5 rounded border border-blue-500/30">
                  SOC ANALYST CONSOLE
                </span>
              </h1>
              <p className="text-xs text-gray-400">
                Two-Stage ML Pipeline • Isolation Forest + PyTorch Autoencoder + LightGBM + SHAP
              </p>
            </div>
          </div>

          <div className="flex items-center space-x-4">
            {getStatusBadge()}
            {status !== 'connected' && (
              <button
                onClick={reconnect}
                className="text-xs bg-gray-800 hover:bg-gray-700 text-gray-300 px-3 py-1.5 rounded-lg border border-gray-700 font-mono transition-colors"
              >
                Reconnect
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Main Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 md:p-6 space-y-6">
        {/* KPI Metrics Dashboard Row */}
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4">
          <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 shadow-md flex items-center justify-between">
            <div>
              <div className="text-xs text-gray-400 font-medium">Total Events Scored</div>
              <div className="text-2xl font-bold font-mono text-gray-100 mt-1">
                {eventStats.totalEvents.toLocaleString()}
              </div>
            </div>
            <Activity className="w-8 h-8 text-blue-400 bg-blue-500/10 p-1.5 rounded-lg" />
          </div>

          <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 shadow-md flex items-center justify-between">
            <div>
              <div className="text-xs text-gray-400 font-medium">Flagged Alerts</div>
              <div className="text-2xl font-bold font-mono text-red-400 mt-1">
                {alerts.length}
              </div>
            </div>
            <ShieldAlert className="w-8 h-8 text-red-400 bg-red-500/10 p-1.5 rounded-lg" />
          </div>

          <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 shadow-md flex items-center justify-between">
            <div>
              <div className="text-xs text-gray-400 font-medium">Alert Budget Rate</div>
              <div className="text-2xl font-bold font-mono text-emerald-400 mt-1">
                {eventStats.totalEvents > 0
                  ? `${((alerts.length / eventStats.totalEvents) * 100).toFixed(1)}%`
                  : '0.0%'}
              </div>
            </div>
            <Layers className="w-8 h-8 text-emerald-400 bg-emerald-500/10 p-1.5 rounded-lg" />
          </div>

          <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 shadow-md flex items-center justify-between">
            <div>
              <div className="text-xs text-gray-400 font-medium">Latest Scored Entity</div>
              <div className="text-sm font-bold font-mono text-purple-300 mt-1 truncate max-w-[140px]">
                {latestEvent ? latestEvent.entity_id : 'Initializing...'}
              </div>
            </div>
            <Radio className="w-8 h-8 text-purple-400 bg-purple-500/10 p-1.5 rounded-lg animate-pulse" />
          </div>
        </div>

        {/* Real-time Threat Analytics Charts */}
        <RiskScoreChart alerts={alerts} />

        {/* Ranked Live Alert Queue */}
        <div className="flex-1">
          <AlertQueue alerts={alerts} onSelectEntity={(id) => setSelectedEntity(id)} />
        </div>
      </main>

      {/* Entity Drilldown Modal */}
      {selectedEntity && (
        <EntityDrilldown entityId={selectedEntity} onClose={() => setSelectedEntity(null)} />
      )}
    </div>
  );
}
export default App;
