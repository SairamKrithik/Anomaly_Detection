import React, { useState, useEffect } from 'react';
import { fetchEntityHistory } from '../api';
import { X, User, Server, Cpu, ShieldAlert, Clock, Database, HardDrive } from 'lucide-react';

export function EntityDrilldown({ entityId, onClose }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!entityId) return;
    setLoading(true);
    fetchEntityHistory(entityId).then((res) => {
      setData(res);
      setLoading(false);
    });
  }, [entityId]);

  if (!entityId) return null;

  const profile = data?.profile_snapshot || {};
  const alerts = data?.recent_alerts || [];

  const getEntityIcon = (id) => {
    if (id?.startsWith('svc_')) return <Server className="w-6 h-6 text-purple-400" />;
    if (id?.startsWith('device_')) return <Cpu className="w-6 h-6 text-emerald-400" />;
    return <User className="w-6 h-6 text-blue-400" />;
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="bg-[#111827] border border-gray-800 rounded-2xl w-full max-w-3xl max-h-[90vh] overflow-hidden flex flex-col shadow-2xl">
        {/* Header */}
        <div className="bg-[#1F2937] px-6 py-4 border-b border-gray-800 flex items-center justify-between">
          <div className="flex items-center space-x-3">
            {getEntityIcon(entityId)}
            <div>
              <h2 className="text-lg font-bold text-gray-100 font-mono">{entityId}</h2>
              <p className="text-xs text-gray-400 uppercase tracking-wider">
                Entity Behavioral Profile & History
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg bg-gray-800 text-gray-400 hover:text-white hover:bg-gray-700 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content Body */}
        <div className="p-6 overflow-y-auto space-y-6">
          {loading ? (
            <div className="text-center py-12 font-mono text-sm text-gray-400 animate-pulse">
              Loading entity baseline profile from database...
            </div>
          ) : (
            <>
              {/* Profile Snapshot Stats Grid */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4 flex items-center space-x-3">
                  <Clock className="w-8 h-8 text-blue-400 p-1.5 bg-blue-500/10 rounded-lg" />
                  <div>
                    <div className="text-xs text-gray-400">Habitual Login Hour</div>
                    <div className="text-base font-bold font-mono text-gray-200">
                      {profile.ewma_login_hour !== undefined ? `${profile.ewma_login_hour.toFixed(1)}:00` : 'N/A'}
                    </div>
                  </div>
                </div>

                <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4 flex items-center space-x-3">
                  <Database className="w-8 h-8 text-purple-400 p-1.5 bg-purple-500/10 rounded-lg" />
                  <div>
                    <div className="text-xs text-gray-400">EWMA Avg Session</div>
                    <div className="text-base font-bold font-mono text-gray-200">
                      {profile.ewma_duration_mean ? `${(profile.ewma_duration_mean / 60).toFixed(1)} mins` : 'N/A'}
                    </div>
                  </div>
                </div>

                <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4 flex items-center space-x-3">
                  <HardDrive className="w-8 h-8 text-emerald-400 p-1.5 bg-emerald-500/10 rounded-lg" />
                  <div>
                    <div className="text-xs text-gray-400">Event History Count</div>
                    <div className="text-base font-bold font-mono text-gray-200">
                      {profile.event_count !== undefined ? profile.event_count : 'N/A'}
                    </div>
                  </div>
                </div>
              </div>

              {/* Seen Resources & Known Devices Memory */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4">
                  <h4 className="text-xs font-bold text-gray-400 uppercase tracking-wider mb-2">
                    Known Typical Resources ({profile.seen_resources?.length || 0})
                  </h4>
                  <div className="flex flex-wrap gap-1.5">
                    {profile.seen_resources?.map((res, i) => (
                      <span key={i} className="text-xs font-mono bg-gray-800 text-blue-300 px-2 py-0.5 rounded border border-gray-700">
                        {res}
                      </span>
                    )) || <span className="text-xs text-gray-500">None logged</span>}
                  </div>
                </div>

                <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4">
                  <h4 className="text-xs font-bold text-gray-400 uppercase tracking-wider mb-2">
                    Known Device Fingerprints ({profile.known_devices?.length || 0})
                  </h4>
                  <div className="space-y-1">
                    {profile.known_devices?.map((dev, i) => (
                      <div key={i} className="text-xs font-mono bg-gray-800 text-emerald-300 px-2 py-1 rounded border border-gray-700 truncate">
                        {dev}
                      </div>
                    )) || <span className="text-xs text-gray-500">None logged</span>}
                  </div>
                </div>
              </div>

              {/* Historical Flagged Alerts */}
              <div>
                <h3 className="text-sm font-bold text-gray-200 uppercase tracking-wider mb-3 flex items-center gap-2">
                  <ShieldAlert className="w-4 h-4 text-red-400" />
                  Historical Flagged Alerts ({alerts.length})
                </h3>

                {alerts.length === 0 ? (
                  <div className="bg-gray-900/40 border border-gray-800 rounded-xl p-6 text-center text-xs text-gray-500">
                    No persistent alerts stored in database for this entity.
                  </div>
                ) : (
                  <div className="space-y-2">
                    {alerts.map((a) => (
                      <div key={a.id} className="bg-gray-900/60 border border-gray-800 rounded-lg p-3 flex items-center justify-between text-xs font-mono">
                        <div>
                          <span className="font-bold text-red-400 uppercase mr-3">
                            {a.anomaly_type ? a.anomaly_type.replace(/_/g, ' ') : 'Alert'}
                          </span>
                          <span className="text-gray-400">{a.timestamp}</span>
                        </div>
                        <div className="bg-red-500/20 text-red-300 font-bold px-2 py-0.5 rounded border border-red-500/30">
                          Score: {(a.risk_score * 100).toFixed(1)}%
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
