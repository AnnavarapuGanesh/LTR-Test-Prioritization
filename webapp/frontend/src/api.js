
import axios from 'axios';

const api = axios.create({
    baseURL: 'http://localhost:8000/api', // FastAPI default port
});

export const loadData = async () => {
    const response = await api.post('/load-data');
    return response.data;
};

export const trainModels = async (models) => {
    const response = await api.post('/train', { models });
    return response.data;
};

export const getResults = async () => {
    const response = await api.get('/results');
    return response.data;
};

export const getShapValues = async (modelName) => {
    const response = await api.get(`/shap/${modelName}`);
    return response.data;
};

export const getRankings = async (modelName) => {
    const response = await api.get(`/rankings/${modelName}`);
    return response.data;
};

export default api;
