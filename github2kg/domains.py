"""Domain taxonomy (a SKOS scheme in the graph) and a keyword prefilter.

The LLM chooses from these closed lists; the keyword score only decides whether a
search hit is worth an LLM call, and is the fallback classification with provider=none.
"""
from __future__ import annotations

import re

DOMAIN_NS = "https://brainkb.org/github2kg/domain/"

PRIMARY_DOMAINS: dict[str, str] = {
    "neuroscience": "Neuroscience",
    "bioinformatics_genomics": "Bioinformatics and genomics",
    "biomedical_imaging": "Biomedical imaging (non-neuro)",
    "clinical_health": "Clinical and health informatics",
    "cell_molecular_biology": "Cell and molecular biology (non-neuro)",
    "ecology_evolution": "Ecology and evolution",
    "machine_learning": "General machine learning",
    "computer_vision": "Computer vision",
    "natural_language_processing": "Natural language processing",
    "physics_engineering": "Physics and engineering",
    "chemistry_materials": "Chemistry and materials",
    "earth_climate": "Earth and climate science",
    "psychology_social_science": "Psychology and social science",
    "data_infrastructure": "Research data infrastructure",
    "software_tooling": "General software tooling",
    "other": "Other",
}

# neuroscience sub-domain id -> (label, keywords). Keywords are matched as whole words,
# case-insensitively, on description + topics + README.
NEURO_SUBDOMAINS: dict[str, tuple[str, list[str]]] = {
    "electrophysiology": ("Electrophysiology", ["electrophysiology", "ephys", "patch clamp", "patch-clamp", "lfp", "local field potential", "neuropixels", "intracellular recording", "extracellular recording", "multi-electrode", "mea"]),
    "spike_sorting": ("Spike sorting", ["spike sorting", "spike-sorting", "kilosort", "spikeinterface", "mountainsort", "spike detection"]),
    "optical_physiology": ("Optical physiology / calcium imaging", ["calcium imaging", "two-photon", "2-photon", "2p imaging", "gcamp", "suite2p", "caiman", "voltage imaging", "fiber photometry", "miniscope"]),
    "structural_mri": ("Structural MRI", ["structural mri", "t1-weighted", "cortical thickness", "freesurfer", "brain segmentation", "voxel-based morphometry"]),
    "functional_mri": ("Functional MRI", ["fmri", "bold", "functional mri", "resting-state", "resting state", "fmriprep", "functional connectivity"]),
    "diffusion_mri": ("Diffusion MRI and tractography", ["diffusion mri", "dmri", "dti", "tractography", "diffusion tensor", "white matter tract"]),
    "eeg_meg": ("EEG / MEG / iEEG", ["eeg", "meg", "ieeg", "ecog", "electroencephalography", "magnetoencephalography", "erp", "event-related potential", "mne-python"]),
    "connectomics": ("Connectomics", ["connectome", "connectomics", "synapse detection", "em segmentation", "neuron reconstruction", "flywire", "microns", "hemibrain", "neuprint"]),
    "neuroanatomy_atlases": ("Neuroanatomy and brain atlases", ["brain atlas", "allen ccf", "common coordinate framework", "brain registration", "neuroanatomy", "brain region", "brainglobe", "waxholm"]),
    "neural_microscopy": ("Neural microscopy and histology", ["light-sheet", "lightsheet", "histology", "cleared tissue", "dendritic spine", "neuron tracing", "morphology reconstruction", "neuromorpho"]),
    "neural_omics": ("Neural transcriptomics and cell types", ["single-cell", "scrna-seq", "snrna-seq", "spatial transcriptomics", "cell type", "cell types", "patch-seq", "merfish"]),
    "behavior": ("Behavior and pose tracking", ["pose estimation", "behavioral tracking", "behaviour", "behavior analysis", "deeplabcut", "sleap", "animal tracking", "keypoint"]),
    "computational_modeling": ("Computational neuroscience and modeling", ["computational neuroscience", "neural model", "neuron model", "hodgkin-huxley", "neural mass", "biophysical model", "neural dynamics", "brain simulation", "neuron simulator"]),
    "spiking_networks": ("Spiking neural networks and neuromorphic", ["spiking neural network", "spiking network", "snn", "neuromorphic", "nest simulator", "brian2", "leaky integrate-and-fire"]),
    "bci_neurotech": ("Brain-computer interfaces and neurotechnology", ["brain-computer interface", "brain computer interface", "bci", "neuroprosthetic", "neural decoding", "neurofeedback"]),
    "neural_data_standards": ("Neuroinformatics and data standards", ["nwb", "neurodata without borders", "bids", "brain imaging data structure", "dandi", "openneuro", "neuroinformatics", "nidm"]),
    "clinical_neuro": ("Clinical neuroscience and neurology", ["epilepsy", "seizure", "alzheimer", "parkinson", "stroke", "neurodegeneration", "multiple sclerosis", "dementia", "schizophrenia"]),
    "cognitive_neuro": ("Cognitive and systems neuroscience", ["cognitive neuroscience", "decision making", "working memory", "psychophysics", "systems neuroscience", "neural coding", "population coding"]),
    "neural_stimulation": ("Neuromodulation and stimulation", ["optogenetics", "tms", "transcranial", "deep brain stimulation", "dbs", "neurostimulation", "tdcs"]),
    "neuro_general": ("Neuroscience (general)", ["neuroscience", "neuron", "neurons", "neural", "brain", "cortex", "hippocampus", "neuroimaging", "neurophysiology"]),
}

_PATTERNS = {k: [re.compile(rf"(?<![A-Za-z0-9]){re.escape(w)}(?![A-Za-z0-9])", re.I) for w in words]
             for k, (_, words) in NEURO_SUBDOMAINS.items()}


def keyword_profile(text: str) -> dict[str, list[str]]:
    """sub-domain -> distinct keywords found."""
    out: dict[str, list[str]] = {}
    for k, pats in _PATTERNS.items():
        hits = sorted({m.group(0).lower() for p in pats for m in [p.search(text)] if m})
        if hits:
            out[k] = hits
    return out


def neuro_score(profile: dict[str, list[str]]) -> int:
    """Distinct keyword hits; 'neuro_general' words count half (they are ambiguous:
    'neural network' is mostly machine learning)."""
    s = 0.0
    for k, hits in profile.items():
        s += len(hits) * (0.5 if k == "neuro_general" else 1.0)
    return int(s)


def heuristic_classification(text: str) -> dict:
    prof = keyword_profile(text)
    score = neuro_score(prof)
    subs = sorted((k for k in prof if k != "neuro_general"), key=lambda k: -len(prof[k]))[:4]
    is_neuro = score >= 2
    return {
        "is_neuroscience": is_neuro,
        "primary_domain": "neuroscience" if is_neuro else "other",
        "neuroscience_subdomains": subs or (["neuro_general"] if is_neuro else []),
        "domain_confidence": min(0.9, 0.2 + 0.1 * score) if is_neuro else 0.3,
        "domain_rationale": "keyword heuristic: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in prof.items()) if prof else "keyword heuristic: no neuroscience keywords",
        "keyword_score": score,
        "keyword_profile": prof,
    }
