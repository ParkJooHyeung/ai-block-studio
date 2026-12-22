export * from './types';
export { EngineError, type EngineErrorCode } from './core/errors';
export { Rng } from './core/rng';
export { createEngine, createModel, type EngineOptions } from './engine';
export { parseCSV, tableToDataset, loadCSV, type Table, type ColumnInfo, type ToDatasetOptions } from './data/csv';
export { selectFeatures, normalize, computeStats, split, take, subsample, resampleGroups, type NormStats } from './data/preprocess';
export { generators, spiral, circles, xor, blobs, moons, linearData } from './data/generators';
export { datasetFromJSON } from './data/samples';
export { accuracy, confusionMatrix, mse, r2, buildEval } from './eval/metrics';
export { KNNModel } from './models/knn';
export { LinearModel, DIVERGE_LOSS } from './models/linear';
export { MLPModel, MLP_DEFAULTS } from './models/mlp';
export { TransferModel, TRANSFER_DEFAULTS } from './models/transfer';
export { Network } from './models/network';
export {
  registerFeatureExtractor,
  preloadFeatureExtractor,
  configureMobileNet,
  pixelFeatures,
  type FeatureExtractor,
  type MobileNetOptions,
} from './models/features';
export { minmax, featureStats, makeFeature, type MinMaxStats, type FeatureOp } from './data/preprocess';
export { logicGate } from './data/generators';
export { TreeModel, gini } from './models/tree';
export { PerceptronModel } from './models/perceptron';
export { KMeansModel } from './models/kmeans';
export { LogisticModel, sigmoid } from './models/logistic';
export {
  collectMetrics,
  gradeChallenge,
  describeGoal,
  type ChallengeCard,
  type ChallengeGoal,
  type ChallengeResult,
  type GoalResult,
  type MetricName,
  type RunRecord,
  type Metrics,
  type BlockCheck,
} from './eval/challenge';
