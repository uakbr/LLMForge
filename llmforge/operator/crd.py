"""Custom Resource Definition manifests for TrainingJob."""

TRAINING_JOB_CRD = {
    "apiVersion": "apiextensions.k8s.io/v1",
    "kind": "CustomResourceDefinition",
    "metadata": {
        "name": "trainingjobs.llmforge.io",
    },
    "spec": {
        "group": "llmforge.io",
        "names": {
            "kind": "TrainingJob",
            "plural": "trainingjobs",
            "singular": "trainingjob",
            "shortNames": ["tjob"],
        },
        "scope": "Namespaced",
        "versions": [
            {
                "name": "v1alpha1",
                "served": True,
                "storage": True,
                "schema": {
                    "openAPIV3Schema": {
                        "type": "object",
                        "properties": {
                            "spec": {
                                "type": "object",
                                "required": ["algorithm", "model", "dataset", "training"],
                                "properties": {
                                    "algorithm": {"type": "string"},
                                    "model": {
                                        "type": "object",
                                        "properties": {
                                            "name": {"type": "string"},
                                            "revision": {"type": "string"},
                                        },
                                        "required": ["name"],
                                    },
                                    "dataset": {
                                        "type": "object",
                                        "properties": {
                                            "name": {"type": "string"},
                                            "split": {"type": "string"},
                                        },
                                        "required": ["name"],
                                    },
                                    "training": {
                                        "type": "object",
                                        "properties": {
                                            "epochs": {"type": "integer"},
                                            "batchSize": {"type": "integer"},
                                            "learningRate": {"type": "number"},
                                            "distributed": {
                                                "type": "object",
                                                "properties": {
                                                    "worldSize": {"type": "integer"},
                                                    "backend": {"type": "string"},
                                                },
                                            },
                                        },
                                    },
                                    "resources": {"type": "object"},
                                    "checkpointing": {"type": "object"},
                                    "profiling": {"type": "object"},
                                },
                            }
                        },
                    }
                },
            }
        ],
    },
}
