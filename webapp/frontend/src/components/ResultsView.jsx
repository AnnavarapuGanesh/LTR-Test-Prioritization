import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Bar, Line } from 'react-chartjs-2';
import {
    Chart as ChartJS, CategoryScale, LinearScale, LogarithmicScale, BarElement, PointElement, LineElement, Title, Tooltip, Legend,
} from 'chart.js';
import { getRankings, getShapValues } from '../api';

ChartJS.register(CategoryScale, LinearScale, LogarithmicScale, BarElement, PointElement, LineElement, Title, Tooltip, Legend);

const COLORS = [
    'rgba(99, 102, 241, 0.8)', // Indigo
    'rgba(16, 185, 129, 0.8)', // Emerald
    'rgba(244, 63, 94, 0.8)'   // Rose
];

const BORDER_COLORS = [
    'rgba(99, 102, 241, 1)',
    'rgba(16, 185, 129, 1)',
    'rgba(244, 63, 94, 1)'
];

export const ResultsView = ({ results }) => {
    const [rankings, setRankings] = useState(null);
    const [loadingRankings, setLoadingRankings] = useState(false);

    // SHAP State
    const [shapData, setShapData] = useState(null);
    const [loadingShap, setLoadingShap] = useState(false);

    // Use the best model prioritizing NDCG@10 -> F1 -> ROC-AUC
    const bgMetrics = results?.metrics || [];
    const bestModelObj = bgMetrics.length > 0 ? bgMetrics.reduce((prev, current) => {
        if (Math.abs(prev['NDCG@10'] - current['NDCG@10']) > 0.0001) {
            return prev['NDCG@10'] > current['NDCG@10'] ? prev : current;
        }
        if (Math.abs(prev['F1-Score'] - current['F1-Score']) > 0.0001) {
            return prev['F1-Score'] > current['F1-Score'] ? prev : current;
        }
        return prev['ROC-AUC'] > current['ROC-AUC'] ? prev : current;
    }) : null;
    const bestModel = bestModelObj ? bestModelObj.Model : '';
    const [selectedModel, setSelectedModel] = useState(bestModel);

    // Live Threshold State
    const [thresholdSlider, setThresholdSlider] = useState(0.5);

    // Auto-sync slider to the server's optimal threshold when model switches
    useEffect(() => {
        const cMetrics = bgMetrics.find(m => m.Model === selectedModel);
        if (cMetrics && cMetrics.BestThreshold) {
            setThresholdSlider(cMetrics.BestThreshold);
        }
    }, [selectedModel, bgMetrics]);

    // Compute interactive bin dynamically
    const currentMetrics = bgMetrics.find(m => m.Model === selectedModel);
    const dynamicData = currentMetrics?.DynamicMetrics || [];
    let currentBin = null;
    if (dynamicData.length > 0) {
        currentBin = dynamicData.reduce((prev, curr) =>
            Math.abs(curr.Threshold - thresholdSlider) < Math.abs(prev.Threshold - thresholdSlider) ? curr : prev
        );
    }

    useEffect(() => {
        if (selectedModel) {
            setLoadingRankings(true);
            getRankings(selectedModel).then(data => {
                setRankings(data);
                setLoadingRankings(false);
            }).catch(err => {
                console.error("Error fetching rankings", err);
                setLoadingRankings(false);
            });

            setLoadingShap(true);
            getShapValues(selectedModel).then(data => {
                if (data && data.shap_values && data.feature_names) {
                    processShapData(data);
                } else {
                    setShapData(null);
                }
                setLoadingShap(false);
            }).catch(err => {
                console.error("Error fetching SHAP", err);
                setShapData(null);
                setLoadingShap(false);
            });
        }
    }, [selectedModel]);

    const processShapData = (data) => {
        // Calculate mean absolute SHAP value per feature
        const numSamples = data.shap_values.length;
        const numFeatures = data.feature_names.length;
        const meanShap = new Array(numFeatures).fill(0);

        for (let i = 0; i < numSamples; i++) {
            for (let j = 0; j < numFeatures; j++) {
                meanShap[j] += Math.abs(data.shap_values[i][j] || 0);
            }
        }

        const featureImportance = data.feature_names.map((name, idx) => ({
            name,
            importance: meanShap[idx] / Math.max(numSamples, 1)
        })).sort((a, b) => b.importance - a.importance).slice(0, 15); // Top 15

        setShapData(featureImportance);
    };

    if (!results || !results.metrics) return null;

    const metrics = results.metrics;
    const labels = metrics.map(r => r.Model);

    const createBarData = (metric, label, color) => ({
        labels,
        datasets: [{
            label,
            data: metrics.map(r => r[metric]),
            backgroundColor: color,
            borderRadius: 8,
        }],
    });

    const createCurveData = (curveType) => {
        return {
            datasets: metrics.map((model, idx) => {
                let data = [];
                if (curveType === 'ROC') {
                    const fpr = model.ROC_Curve.FPR;
                    const tpr = model.ROC_Curve.TPR;
                    data = fpr.map((x, i) => ({ x: x, y: tpr[i] }));
                } else if (curveType === 'DET') {
                    const far = model.DET_Curve.FAR;
                    const frr = model.DET_Curve.FRR;
                    data = far.map((x, i) => ({ x: x, y: frr[i] }));
                }

                return {
                    label: model.Model,
                    data: data,
                    borderColor: BORDER_COLORS[idx % BORDER_COLORS.length],
                    backgroundColor: COLORS[idx % COLORS.length],
                    borderWidth: 2,
                    pointRadius: 0,
                    pointHoverRadius: 4,
                    fill: false,
                    tension: 0.1
                };
            })
        };
    };

    const barOptions = {
        responsive: true,
        plugins: { legend: { position: 'top', labels: { color: '#cbd5e1' } } },
        scales: {
            y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.1)' } },
            x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
        },
    };

    const rocOptions = {
        responsive: true,
        plugins: {
            legend: { position: 'top', labels: { color: '#cbd5e1' } },
            title: { display: true, text: 'ROC Curve', color: '#e2e8f0' }
        },
        scales: {
            x: { type: 'linear', title: { display: true, text: 'False Positive Rate', color: '#94a3b8' }, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.1)' } },
            y: { type: 'linear', title: { display: true, text: 'True Positive Rate', color: '#94a3b8' }, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.1)' } }
        }
    };

    const detOptions = {
        responsive: true,
        plugins: {
            legend: { position: 'top', labels: { color: '#cbd5e1' } },
            title: { display: true, text: 'DET Curve', color: '#e2e8f0' }
        },
        scales: {
            x: { type: 'logarithmic', title: { display: true, text: 'False Alarm Rate (FAR)', color: '#94a3b8' }, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.1)' } },
            y: { type: 'logarithmic', title: { display: true, text: 'Miss Rate (FRR)', color: '#94a3b8' }, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.1)' } }
        }
    };

    return (
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="flex flex-col gap-8 mt-4">
            {/* Split Header */}
            <div className="flex gap-4 p-4 bg-gradient-to-r from-indigo-900/50 to-slate-800 rounded-xl border border-indigo-500/20 shadow-lg items-center">
                <div className="flex-1 text-center border-r border-indigo-500/20">
                    <p className="text-sm text-indigo-300 tracking-wider">TRAIN DATASET</p>
                    <p className="text-2xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-indigo-400">{results.train_size.toLocaleString()} instances</p>
                </div>
                <div className="flex-1 text-center">
                    <p className="text-sm text-emerald-300 tracking-wider">TEST DATASET</p>
                    <p className="text-2xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-emerald-400 to-teal-400">{results.test_size.toLocaleString()} instances</p>
                </div>
            </div>

            {/* Model Comparison Highlights */}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                {metrics.map(model => {
                    const isBest = model.Model === bestModel;
                    return (
                        <div key={model.Model} className={`relative p-4 rounded-xl border ${isBest ? 'bg-gradient-to-br from-indigo-900/60 to-slate-800 border-indigo-500 shadow-lg shadow-indigo-500/20' : 'bg-slate-800/50 border-slate-700'} hover:border-indigo-400 transition-colors`}>
                            {isBest && <div className="absolute -top-3 left-4 bg-indigo-500 text-white text-[10px] font-bold px-2 py-1 rounded-full uppercase tracking-widest shadow-lg shadow-indigo-500/50">Best Model</div>}
                            <h3 className={`text-lg font-bold mb-3 ${isBest ? 'text-indigo-300' : 'text-slate-300'}`}>{model.Model}</h3>
                            <div className="space-y-2 text-sm">
                                <div className="flex justify-between">
                                    <span className="text-slate-400">NDCG@10</span>
                                    <span className="font-mono text-white">{model['NDCG@10'].toFixed(4)}</span>
                                </div>
                                <div className="flex justify-between">
                                    <span className="text-slate-400">Accuracy</span>
                                    <span className="font-mono text-emerald-400">{(model['Accuracy'] * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between">
                                    <span className="text-slate-400">ROC-AUC</span>
                                    <span className="font-mono text-purple-400">{model['ROC-AUC'].toFixed(4)}</span>
                                </div>
                                <div className="flex justify-between">
                                    <span className="text-slate-400">F1-Score</span>
                                    <span className="font-mono text-white">{model['F1-Score'].toFixed(4)}</span>
                                </div>
                            </div>
                        </div>
                    );
                })}
            </div>

            {/* Core Bar Charts */}
            <div className="grid grid-cols-2 gap-6">
                <div className="card shadow-xl border-t border-t-indigo-500/20">
                    <h2 className="text-xl mb-4 text-center bg-clip-text text-transparent bg-gradient-to-r from-indigo-400 to-blue-400">Ranking Quality (NDCG@10)</h2>
                    <Bar options={barOptions} data={createBarData('NDCG@10', 'NDCG Score', COLORS[0])} />
                </div>
                <div className="card shadow-xl border-t border-t-emerald-500/20">
                    <h2 className="text-xl mb-4 text-center bg-clip-text text-transparent bg-gradient-to-r from-emerald-400 to-teal-400">Time Saved (%)</h2>
                    <Bar options={barOptions} data={createBarData('TimeSaved@10', 'Time Saved', COLORS[1])} />
                </div>
            </div>

            {/* Classification Tuning Dashboard */}
            {currentBin && (
                <div className="card shadow-2xl border border-rose-500/30 bg-gradient-to-br from-slate-900 to-slate-800 transition-all hover:border-rose-400/50">
                    <h2 className="text-xl mb-6 font-bold flex items-center gap-3 text-rose-300">
                        <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M12 6V4m0 2a2 2 0 100 4m0-4a2 2 0 110 4m-6 8a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4m6 6v10m6-2a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4"></path></svg>
                        Probability Threshold Tuner - {selectedModel}
                    </h2>

                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                        {/* Interactive Threshold Control */}
                        <div className="flex flex-col gap-6 bg-slate-800/50 p-6 rounded-xl border border-slate-700">
                            <div>
                                <label className="flex justify-between text-sm font-medium text-slate-300 mb-2">
                                    <span>Classification Threshold</span>
                                    <span className="text-rose-400 font-mono font-bold bg-slate-900 px-2 py-0.5 rounded">{thresholdSlider.toFixed(2)}</span>
                                </label>
                                <input
                                    type="range"
                                    min="0.10" max="0.90" step="0.01"
                                    value={thresholdSlider}
                                    onChange={(e) => setThresholdSlider(parseFloat(e.target.value))}
                                    className="w-full h-2 bg-slate-700 rounded-lg appearance-none cursor-pointer hover:bg-slate-600 transition-all"
                                />
                                <div className="flex justify-between text-xs text-slate-500 mt-2 px-1">
                                    <span>0.10 (High Recall)</span>
                                    <span>0.50</span>
                                    <span>0.90 (High Precision)</span>
                                </div>
                            </div>

                            <div className="grid grid-cols-2 gap-4">
                                <div className="bg-slate-900/80 p-4 rounded-lg border border-slate-700/50">
                                    <p className="text-xs text-slate-400 uppercase tracking-wider mb-1">Live Recall</p>
                                    <p className={`text-2xl font-mono ${currentBin.Recall >= 0.7 ? 'text-emerald-400 font-bold jump-anim' : 'text-amber-400'}`}>{(currentBin.Recall * 100).toFixed(1)}%</p>
                                </div>
                                <div className="bg-slate-900/80 p-4 rounded-lg border border-slate-700/50">
                                    <p className="text-xs text-slate-400 uppercase tracking-wider mb-1">Live F1 Score</p>
                                    <p className={`text-2xl font-mono ${currentBin["F1-Score"] >= 0.7 ? 'text-indigo-400 font-bold jump-anim' : 'text-slate-300'}`}>{(currentBin["F1-Score"] * 100).toFixed(1)}%</p>
                                </div>
                                <div className="bg-slate-900/80 p-4 rounded-lg border border-slate-700/50">
                                    <p className="text-xs text-slate-400 uppercase tracking-wider mb-1">Live Precision</p>
                                    <p className="text-2xl font-mono text-purple-400">{(currentBin.Precision * 100).toFixed(1)}%</p>
                                </div>
                                <div className="bg-slate-900/80 p-4 rounded-lg border border-slate-700/50">
                                    <p className="text-xs text-slate-400 uppercase tracking-wider mb-1">Live Balanced Acc</p>
                                    <p className={`text-2xl font-mono ${currentBin.Accuracy >= 0.8 ? 'text-teal-400 font-bold jump-anim' : 'text-slate-400'}`}>{(currentBin.Accuracy * 100).toFixed(1)}%</p>
                                </div>
                            </div>
                        </div>

                        {/* Interactive Heatmap Matrix */}
                        <div className="flex flex-col items-center justify-center bg-slate-800/50 p-6 rounded-xl border border-slate-700">
                            <h3 className="text-sm font-bold text-slate-300 mb-4 uppercase tracking-widest">Confusion Matrix</h3>
                            <div className="grid grid-cols-2 gap-2 text-center w-full max-w-sm">
                                <div className="bg-gradient-to-br from-emerald-900/80 to-emerald-800/40 p-4 rounded-tl-xl border border-emerald-500/30">
                                    <div className="text-emerald-400/80 text-xs mb-1 font-bold">TRUE NEGATIVES</div>
                                    <div className="text-2xl font-mono text-emerald-300">{currentBin.TN}</div>
                                </div>
                                <div className="bg-gradient-to-br from-rose-900/60 to-rose-800/20 p-4 rounded-tr-xl border border-rose-500/30">
                                    <div className="text-rose-400/80 text-xs mb-1 font-bold">FALSE POSITIVES</div>
                                    <div className="text-2xl font-mono text-rose-300">{currentBin.FP}</div>
                                </div>
                                <div className="bg-gradient-to-br from-amber-900/60 to-amber-800/20 p-4 rounded-bl-xl border border-amber-500/30">
                                    <div className="text-amber-400/80 text-xs mb-1 font-bold">FALSE NEGATIVES</div>
                                    <div className="text-2xl font-mono text-amber-300">{currentBin.FN}</div>
                                </div>
                                <div className="bg-gradient-to-br from-indigo-900/80 to-indigo-800/40 p-4 rounded-br-xl border border-indigo-500/30">
                                    <div className="text-indigo-400/80 text-xs mb-1 font-bold">TRUE POSITIVES</div>
                                    <div className="text-2xl font-mono text-indigo-300">{currentBin.TP}</div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            )}

            {/* ROC and DET Curves */}
            <div className="grid grid-cols-2 gap-6">
                <div className="card shadow-xl border border-slate-700/50 bg-slate-900/60 transition-transform hover:-translate-y-1">
                    <Line options={rocOptions} data={createCurveData('ROC')} />
                </div>
                <div className="card shadow-xl border border-slate-700/50 bg-slate-900/60 transition-transform hover:-translate-y-1">
                    <Line options={detOptions} data={createCurveData('DET')} />
                </div>
            </div>

            {/* Master Metrics Table */}
            <div className="card overflow-hidden shadow-2xl border border-slate-700">
                <h2 className="mb-4 text-2xl font-semibold flex items-center gap-3">
                    <span className="bg-indigo-500 text-white rounded p-1 shadow-lg shadow-indigo-500/30">
                        <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M9 17v-2m3 2v-4m3 4v-6m2 10H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"></path></svg>
                    </span>
                    Performance Matrix
                </h2>
                <div className="overflow-x-auto relative rounded-lg border border-slate-700/50">
                    <table className="w-full text-left border-collapse text-sm whitespace-nowrap">
                        <thead className="bg-slate-800/80 uppercase text-xs text-indigo-200">
                            <tr>
                                <th className="p-4 rounded-tl-lg font-semibold tracking-wider">Model</th>
                                <th className="p-4 font-semibold tracking-wider">Accuracy</th>
                                <th className="p-4 font-semibold tracking-wider">Bal. Acc</th>
                                <th className="p-4 font-semibold tracking-wider text-emerald-300">Precision</th>
                                <th className="p-4 font-semibold tracking-wider text-emerald-300">Recall</th>
                                <th className="p-4 font-semibold tracking-wider text-emerald-300">F1-Score</th>
                                <th className="p-4 font-semibold tracking-wider text-purple-300">ROC-AUC</th>
                                <th className="p-4 font-semibold tracking-wider">MCC</th>
                                <th className="p-4 font-semibold tracking-wider">Kappa</th>
                                <th className="p-4 font-semibold tracking-wider text-rose-300">FPR</th>
                                <th className="p-4 font-semibold tracking-wider text-rose-300 rounded-tr-lg">FNR</th>
                            </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-700/50 bg-slate-900/40">
                            {metrics.map((row, i) => (
                                <tr key={i} className="hover:bg-slate-800/60 transition-colors">
                                    <td className="p-4 font-bold text-indigo-400">{row.Model}</td>
                                    <td className="p-4 font-mono">{(row["Accuracy"] * 100).toFixed(2)}%</td>
                                    <td className="p-4 font-mono">{(row["BalancedAccuracy"] * 100).toFixed(2)}%</td>
                                    <td className="p-4 font-mono text-emerald-400/80">{row["Precision"].toFixed(4)}</td>
                                    <td className="p-4 font-mono text-emerald-400/80">{row["Recall"].toFixed(4)}</td>
                                    <td className="p-4 font-mono text-emerald-400 font-bold">{row["F1-Score"].toFixed(4)}</td>
                                    <td className="p-4 font-mono text-purple-400 font-bold">{row["ROC-AUC"].toFixed(4)}</td>
                                    <td className="p-4 font-mono">{row["MatthewsCorrelation"].toFixed(4)}</td>
                                    <td className="p-4 font-mono">{row["CohenKappa"].toFixed(4)}</td>
                                    <td className="p-4 font-mono text-rose-400/80">{(row["FalsePositiveRate"] * 100).toFixed(2)}%</td>
                                    <td className="p-4 font-mono text-rose-400/80">{(row["FalseNegativeRate"] * 100).toFixed(2)}%</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            </div>

            {/* Test Prioritization Preview Table Area */}
            <div className="mt-6 mb-8 p-[2px] bg-gradient-to-br from-indigo-500 to-purple-600 rounded-2xl shadow-2xl shadow-indigo-500/20">
                <div className="bg-slate-900 rounded-[14px] p-6 h-full">
                    <div className="flex justify-between items-end mb-6 border-b border-slate-700 pb-4">
                        <div>
                            <h2 className="text-2xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-white to-gray-400">
                                PRIORITY TEST SCHEDULE
                            </h2>
                            <p className="text-slate-400 text-sm mt-1">Simulated prioritization for an out-of-sample build</p>
                        </div>
                        <div className="flex items-center gap-3">
                            <span className="text-slate-400 text-sm font-medium">Model:</span>
                            <select
                                className="bg-slate-800 border border-slate-600 text-indigo-300 text-sm rounded-lg focus:ring-indigo-500 focus:border-indigo-500 p-2"
                                value={selectedModel}
                                onChange={(e) => setSelectedModel(e.target.value)}
                            >
                                {labels.map(lbl => <option key={lbl} value={lbl}>{lbl}</option>)}
                            </select>
                        </div>
                    </div>

                    {loadingRankings ? (
                        <div className="flex justify-center items-center py-20 text-indigo-400">
                            <svg className="animate-spin h-8 w-8 mr-3" viewBox="0 0 24 24">
                                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"></circle>
                                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                            </svg>
                            Calculating Rankings...
                        </div>
                    ) : rankings ? (
                        <div className="animate-in fade-in slide-in-from-bottom-4 duration-500">

                            {/* Priority Stats Cards */}
                            <div className="grid grid-cols-4 gap-4 mb-6">
                                <div className="bg-slate-800/80 rounded-lg p-4 text-center border border-slate-700">
                                    <div className="text-slate-400 text-xs font-bold tracking-wider mb-1">BUILD ID</div>
                                    <div className="text-xl font-mono text-white">{rankings.build_id}</div>
                                </div>
                                <div className="bg-slate-800/80 rounded-lg p-4 text-center border border-slate-700">
                                    <div className="text-slate-400 text-xs font-bold tracking-wider mb-1">TOTAL TESTS</div>
                                    <div className="text-xl font-mono text-white">{rankings.total_tests}</div>
                                </div>
                                <div className="bg-slate-800/80 rounded-lg p-4 text-center border border-slate-700">
                                    <div className="text-slate-400 text-xs font-bold tracking-wider mb-1">FAILING TESTS</div>
                                    <div className="text-xl font-mono text-rose-400">{rankings.failing_tests}</div>
                                </div>
                                <div className="bg-slate-800/80 rounded-lg p-4 text-center border border-slate-700">
                                    <div className="text-slate-400 text-xs font-bold tracking-wider mb-1">TOP-10 COVERAGE</div>
                                    <div className="text-xl font-mono text-emerald-400">{(rankings.top_10_coverage * 100).toFixed(1)}%</div>
                                </div>
                            </div>

                            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                                {/* Top 10 Ranked */}
                                <div>
                                    <div className="flex items-center gap-2 mb-3">
                                        <div className="bg-emerald-500 p-1.5 rounded text-white shadow shadow-emerald-500/30">
                                            <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M5 13l4 4L19 7"></path></svg>
                                        </div>
                                        <h3 className="font-bold text-emerald-400">RUN FIRST (Top 10)</h3>
                                    </div>
                                    <div className="overflow-hidden rounded-lg border border-slate-700">
                                        <table className="w-full text-left text-sm">
                                            <thead className="bg-slate-800">
                                                <tr>
                                                    <th className="p-3">Rank</th>
                                                    <th className="p-3">Test Name</th>
                                                    <th className="p-3">Score</th>
                                                    <th className="p-3 text-center">Failing</th>
                                                </tr>
                                            </thead>
                                            <tbody className="divide-y divide-slate-800 bg-slate-900">
                                                {rankings.top_10.map((t, idx) => (
                                                    <tr key={t.test_id} className={`hover:bg-slate-800/60 transition-colors ${idx === 0 ? 'bg-indigo-900/30 font-bold' : ''}`}>
                                                        <td className="p-3 text-emerald-400 font-mono">#{t.Rank}</td>
                                                        <td className="p-3">{t.test_name}</td>
                                                        <td className="p-3 text-xs font-mono opacity-70 border-l border-slate-700 bg-slate-800/20">{t.Score.toFixed(4)}</td>
                                                        <td className="p-3 text-center">
                                                            {t.is_failing === 1 ? <span className="text-rose-400 text-lg">■</span> : <span className="opacity-20 text-emerald-400">■</span>}
                                                        </td>
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                    </div>
                                </div>

                                {/* Bottom 10 Ranked */}
                                <div>
                                    <div className="flex items-center gap-2 mb-3">
                                        <div className="bg-rose-500 p-1.5 rounded text-white shadow shadow-rose-500/30">
                                            <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 18L18 6M6 6l12 12"></path></svg>
                                        </div>
                                        <h3 className="font-bold text-rose-400">RUN LAST / SKIP (Bottom 10)</h3>
                                    </div>
                                    <div className="overflow-hidden rounded-lg border border-slate-700 opacity-80 backdrop-blur-sm grayscale-[30%] hover:grayscale-0 transition-all">
                                        <table className="w-full text-left text-sm">
                                            <thead className="bg-slate-800/80">
                                                <tr>
                                                    <th className="p-3">Rank</th>
                                                    <th className="p-3">Test Name</th>
                                                    <th className="p-3">Score</th>
                                                    <th className="p-3 text-center">Failing</th>
                                                </tr>
                                            </thead>
                                            <tbody className="divide-y divide-slate-800/50 bg-slate-900/50">
                                                {rankings.bottom_10.map(t => (
                                                    <tr key={t.test_id} className="hover:bg-slate-800/60 transition-colors">
                                                        <td className="p-3 text-slate-500 font-mono">#{t.Rank}</td>
                                                        <td className="p-3 text-slate-400">{t.test_name}</td>
                                                        <td className="p-3 text-xs font-mono opacity-50 border-l border-slate-700/50 bg-slate-800/10">{t.Score.toFixed(4)}</td>
                                                        <td className="p-3 text-center">
                                                            {t.is_failing === 1 ? <span className="text-rose-400 text-lg">■</span> : <span className="opacity-20 text-emerald-400">■</span>}
                                                        </td>
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                    </div>
                                    <div className="mt-4 p-4 border border-indigo-500/20 rounded-lg bg-indigo-500/5 text-sm text-indigo-200">
                                        <span className="font-bold block mb-1">Why deprioritize these?</span>
                                        These tests show strong historical reliability and low probability of finding bugs in this new build context. Skipping or delaying them saves execution time.
                                    </div>
                                </div>
                            </div>
                        </div>
                    ) : null}
                </div>
            </div>

            {/* Feature Importance Chart */}
            {shapData && shapData.length > 0 && (
                <div className="card shadow-xl border-t border-t-purple-500/20 mt-4 mb-10">
                    <h2 className="text-xl mb-4 text-center bg-clip-text text-transparent bg-gradient-to-r from-purple-400 to-pink-400">Feature Importance (SHAP values) - {selectedModel}</h2>
                    <div className="h-[400px]">
                        <Bar
                            options={{
                                responsive: true,
                                maintainAspectRatio: false,
                                indexAxis: 'y', // horizontal bar chart
                                plugins: { legend: { display: false } },
                                scales: {
                                    x: { title: { display: true, text: 'Mean |SHAP Value| (Impact on Model Output)', color: '#94a3b8' }, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.05)' } },
                                    y: { ticks: { color: '#cbd5e1', font: { size: 11 } }, grid: { display: false } }
                                }
                            }}
                            data={{
                                labels: shapData.map(f => f.name.replace('TES_COM_', '').replace('REC_', '')),
                                datasets: [{
                                    data: shapData.map(f => f.importance),
                                    backgroundColor: 'rgba(168, 85, 247, 0.7)',
                                    borderColor: 'rgba(168, 85, 247, 1)',
                                    borderWidth: 1,
                                    borderRadius: 4,
                                }]
                            }}
                        />
                    </div>
                </div>
            )}

        </motion.div>
    );
};

export default ResultsView;
