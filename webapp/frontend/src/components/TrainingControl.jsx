
import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { trainModels, getResults } from '../api';
import { FaPlay, FaCheckCircle, FaSpinner } from 'react-icons/fa';

const TrainingControl = ({ onTrainingComplete }) => {
    const [loading, setLoading] = useState(false);
    const [models, setModels] = useState({
        LightGBM: true,
        XGBoost: true,
        CatBoost: true
    });
    const [status, setStatus] = useState('idle'); // idle, training, completed

    const handleTrain = async () => {
        setLoading(true);
        setStatus('training');
        try {
            const selectedModels = Object.keys(models).filter(m => models[m]);
            await trainModels(selectedModels);

            // Poll for results
            const interval = setInterval(async () => {
                const res = await getResults();
                if (res.status === 'success') {
                    clearInterval(interval);
                    setLoading(false);
                    setStatus('completed');
                    onTrainingComplete(res.results);
                }
            }, 5000); // Check every 5 seconds

        } catch (error) {
            console.error("Training failed", error);
            setLoading(false);
            setStatus('idle');
        }
    };

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
            className="card"
        >
            <h2>Control Center</h2>
            <div className="grid gap-4">
                <div className="flex flex-wrap gap-3 mb-4">
                    {Object.keys(models).map(model => (
                        <label key={model} className="flex items-center gap-2 cursor-pointer bg-slate-700/50 p-3 rounded-lg hover:bg-slate-700 transition">
                            <input
                                type="checkbox"
                                checked={models[model]}
                                onChange={() => setModels({ ...models, [model]: !models[model] })}
                                className="accent-indigo-500 w-5 h-5"
                            />
                            <span className="font-semibold">{model}</span>
                        </label>
                    ))}
                </div>

                <button
                    onClick={handleTrain}
                    disabled={loading || Object.values(models).every(v => !v)}
                    className={`btn btn-primary w-full py-4 text-lg ${loading ? 'animate-pulse' : ''}`}
                >
                    {loading ? (
                        <>
                            <FaSpinner className="animate-spin" /> Training in Progress...
                        </>
                    ) : status === 'completed' ? (
                        <>
                            <FaCheckCircle /> Retrain Models
                        </>
                    ) : (
                        <>
                            <FaPlay /> Start Experiment
                        </>
                    )}
                </button>

                {loading && (
                    <p className="text-center text-muted text-sm mt-2">
                        This process runs in the background. Please wait while models are trained and evaluated on your large dataset.
                    </p>
                )}
            </div>
        </motion.div>
    );
};

export default TrainingControl;
