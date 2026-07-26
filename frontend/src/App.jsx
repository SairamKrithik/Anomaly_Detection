import React, { useState } from 'react';
import { useAlertStream } from './hooks/useAlertStream';
import { AlertQueue } from './components/AlertQueue';
import { RiskScoreChart } from './components/RiskScoreChart';
import { EntityDrilldown } from './components/EntityDrilldown';
import { Shield, ShieldAlert, Activity, RefreshCw, Radio, Layers, Server, Target, CheckCircle, XCircle, AlertTriangle, Play, Pause, RotateCcw } from 'lucide-react';

export function App() {
  const { alerts, latestEvent, status, eventStats, isStreaming, reconnect, startStream, pauseStream, resetStream } = useAlertStream();
  const [selectedEntity, setSelectedEntity] = useState(null);

  const getStatusBadge = () => {
    if (status === 'connected') {
      if (isStreaming) {
        return (
          <span className="flex items-center space-x-1.5 bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 px-3 py-1 rounded-full text-xs font-mono font-medium shadow-[0_0_12px_rgba(16,185,129,0.15)]">
            <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
            <span>LIVE STREAMING</span>
          </span>
        );
      }
      return (
        <span className="flex items-center space-x-1.5 bg-blue-500/10 text-blue-300 border border-blue-500/30 px-3 py-1 rounded-full text-xs font-mono font-medium">
          <span className="w-2 h-2 rounded-full bg-blue-400" />
          <span>STANDBY / READY</span>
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
    if (status === 'paused') {
      return (
        <span className="flex items-center space-x-1.5 bg-amber-500/10 text-amber-400 border border-amber-500/30 px-3 py-1 rounded-full text-xs font-mono font-medium">
          <span className="w-2 h-2 rounded-full bg-amber-500 animate-pulse" />
          <span>STREAM PAUSED</span>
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

          <div className="flex items-center space-x-3">
            {getStatusBadge()}
            
            <div className="flex items-center bg-[#0B0F19]/80 p-1 rounded-xl border border-gray-800 shadow-inner space-x-1">
              <button
                onClick={startStream}
                disabled={isStreaming}
                title="Start / Resume Live Stream"
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-mono font-medium transition-all duration-200 ${
                  isStreaming
                    ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/40 shadow-[0_0_12px_rgba(16,185,129,0.2)] cursor-default'
                    : 'bg-emerald-600/10 hover:bg-emerald-600/20 text-emerald-300 border border-emerald-500/30 hover:border-emerald-500/50 hover:scale-105 active:scale-95 cursor-pointer animate-glow-emerald'
                }`}
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>Start Stream</span>
              </button>

              <button
                onClick={pauseStream}
                disabled={!isStreaming || status === 'disconnected'}
                title="Pause Live Stream"
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-mono font-medium transition-all duration-200 ${
                  !isStreaming || status === 'disconnected'
                    ? 'bg-gray-800/40 text-gray-600 border border-gray-800/60 cursor-not-allowed'
                    : 'bg-amber-500/10 hover:bg-amber-500/20 text-amber-300 border border-amber-500/30 hover:border-amber-500/50 hover:scale-105 active:scale-95 cursor-pointer'
                }`}
              >
                <Pause className="w-3.5 h-3.5 fill-current" />
                <span>Pause</span>
              </button>

              <button
                onClick={resetStream}
                title="Reset Simulation & Clear Alerts"
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-mono font-medium bg-rose-500/10 hover:bg-rose-500/20 text-rose-300 border border-rose-500/30 hover:border-rose-500/50 hover:scale-105 active:scale-95 transition-all duration-200 cursor-pointer shadow-sm hover:shadow-[0_0_12px_rgba(244,63,94,0.15)]"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Reset</span>
              </button>
            </div>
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
                {eventStats.flaggedAlerts.toLocaleString()}
              </div>
            </div>
            <ShieldAlert className="w-8 h-8 text-red-400 bg-red-500/10 p-1.5 rounded-lg" />
          </div>

          <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 shadow-md flex items-center justify-between">
            <div>
              <div className="text-xs text-gray-400 font-medium">Alert Budget Rate</div>
              <div className="text-2xl font-bold font-mono text-emerald-400 mt-1">
                {eventStats.totalEvents > 0
                  ? `${((eventStats.flaggedAlerts / eventStats.totalEvents) * 100).toFixed(1)}%`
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

        {/* Ground Truth Verification Row */}
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4">
          <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 shadow-md flex items-center justify-between">
            <div>
              <div className="text-xs text-gray-400 font-medium">Precision (TP/Flagged)</div>
              <div className="text-2xl font-bold font-mono text-cyan-400 mt-1">
                {eventStats.flaggedAlerts > 0
                  ? `${((eventStats.truePositives / eventStats.flaggedAlerts) * 100).toFixed(1)}%`
                  : '—'}
              </div>
            </div>
            <Target className="w-8 h-8 text-cyan-400 bg-cyan-500/10 p-1.5 rounded-lg" />
          </div>

          <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 shadow-md flex items-center justify-between">
            <div>
              <div className="text-xs text-gray-400 font-medium">True Positives</div>
              <div className="text-2xl font-bold font-mono text-emerald-400 mt-1">
                {eventStats.truePositives.toLocaleString()}
              </div>
            </div>
            <CheckCircle className="w-8 h-8 text-emerald-400 bg-emerald-500/10 p-1.5 rounded-lg" />
          </div>

          <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 shadow-md flex items-center justify-between">
            <div>
              <div className="text-xs text-gray-400 font-medium">False Positives</div>
              <div className="text-2xl font-bold font-mono text-red-400 mt-1">
                {eventStats.falsePositives.toLocaleString()}
              </div>
            </div>
            <XCircle className="w-8 h-8 text-red-400 bg-red-500/10 p-1.5 rounded-lg" />
          </div>

          <div className="bg-[#111827] border border-gray-800 rounded-xl p-4 shadow-md flex items-center justify-between">
            <div>
              <div className="text-xs text-gray-400 font-medium">Missed Attacks</div>
              <div className="text-2xl font-bold font-mono text-amber-400 mt-1">
                {eventStats.missedAttacks.toLocaleString()}
              </div>
            </div>
            <AlertTriangle className="w-8 h-8 text-amber-400 bg-amber-500/10 p-1.5 rounded-lg" />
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
