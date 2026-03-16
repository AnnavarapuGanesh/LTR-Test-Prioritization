
import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { loadData } from '../api';
import TrainingControl from './TrainingControl';
import ResultsView from './ResultsView';
import { FaDatabase, FaChartLine, FaRobot } from 'react-icons/fa';

const Dashboard = () => {
    const [dataLoaded, setDataLoaded] = useState(false);
    const [stats, setStats] = useState(null);
    const [results, setResults] = useState(null);
    const [loading, setLoading] = useState(false);

    const handleLoadData = async () => {
        setLoading(true);
        try {
            const res = await loadData();
            setStats(res.stats);
            setDataLoaded(true);
        } catch (error) {
            alert("Failed to load data. Ensure backend is running and dataset exists.");
            console.error(error);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="container mx-auto">
            <motion.header
                initial={{ y: -50, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
                className="mb-12 text-center"
            >
                <h1>LTR Test Prioritization</h1>
                <p className="text-xl text-muted">Optimizing CI/CD pipelines with AI-driven test ranking</p>
            </motion.header>

            <div className="grid gap-12">
                {/* Step 1: Data Loading */}
                <section>
                    <motion.div
                        className={`card ${dataLoaded ? 'border-indigo-500/30' : ''}`}
                        whileHover={{ scale: 1.01 }}
                    >
                        <div className="flex justify-between items-center mb-6">
                            <div className="flex items-center gap-4">
                                <div className="p-3 bg-indigo-500/10 rounded-lg text-indigo-400">
                                    <FaDatabase size={24} />
                                </div>
                                <div>
                                    <h2 className="mb-0">Dataset Config</h2>
                                    <p className="text-sm text-muted">Connect to your historical test execution data</p>
                                </div>
                            </div>
                            {dataLoaded && <span className="badge badge-success">Active</span>}
                        </div>

                        {!dataLoaded ? (
                            <button onClick={handleLoadData} disabled={loading} className="btn btn-secondary w-full py-3">
                                {loading ? 'Loading Large Dataset...' : 'Load Dataset (merged_output_154_cols_labeled.csv)'}
                            </button>
                        ) : (
                            <div className="grid grid-cols-2 gap-4 animate-in fade-in">
                                <div className="bg-slate-800 p-4 rounded-lg text-center">
                                    <div className="text-sm text-muted uppercase tracking-wider">Total Rows</div>
                                    <div className="stat-value text-indigo-400">{stats.rows.toLocaleString()}</div>
                                </div>
                                <div className="bg-slate-800 p-4 rounded-lg text-center">
                                    <div className="text-sm text-muted uppercase tracking-wider">Features</div>
                                    <div className="stat-value text-purple-400">{stats.columns}</div>
                                </div>
                            </div>
                        )}
                    </motion.div>
                </section>

                {/* Step 2: Training & Results */}
                <AnimatePresence>
                    {dataLoaded && (
                        <motion.section
                            initial={{ opacity: 0, height: 0 }}
                            animate={{ opacity: 1, height: 'auto' }}
                            exit={{ opacity: 0, height: 0 }}
                            className="grid lg:grid-cols-[350px_1fr] gap-8 items-start"
                        >
                            <TrainingControl onTrainingComplete={setResults} />

                            <div>
                                {results ? (
                                    <ResultsView results={results} />
                                ) : (
                                    <div className="card h-full flex flex-col items-center justify-center min-h-[400px] text-center text-muted border-dashed border-2 border-slate-700 bg-transparent">
                                        <FaRobot size={48} className="mb-4 opacity-50" />
                                        <h3 className="text-xl mb-2">Ready to Optimize</h3>
                                        <p>Select models and start the experiment to view ranking metrics.</p>
                                    </div>
                                )}
                            </div>
                        </motion.section>
                    )}
                </AnimatePresence>
            </div>
        </div>
    );
};

export default Dashboard;
