# Literature review

Reading queue: formation identification, role assignment, unsupervised tactical discovery, multi-agent trajectory analysis, partial observability, sports tracking reconstruction, geometric deep learning, uncertainty quantification and broadcast tracking.

For each verified paper record title, authors, year, DOI/official URL, research problem, dataset, methodology, mathematical approach, metrics, results, limitations, relevance, extension possibilities and verification status. Extract results from the paper and distinguish reported claims from our interpretation. Novelty assessment remains open.

## Verified starting references

### Identifying Team Style in Soccer Using Formations Learned from Spatiotemporal Tracking Data (2014)

Alina Bialkowski, Patrick Lucey, Peter Carr, Yisong Yue, Sridha Sridharan and Iain Matthews. [Caltech repository](https://authors.library.caltech.edu/records/ag3ek-x6861).

Problem: distinguish team styles through formations. Dataset: a season of top-flight Prozone tracking. Approach: role-specific spatial occupancy distributions and entropy minimization. Reported result: formation descriptors improve team identification relative to standard match statistics. Exact metrics, splits and limitations require full-text review. Relevant to unordered formations and role alignment; extend evaluation under controlled partial visibility. Identity and abstract verified.

### SoccerNet Game State Reconstruction: End-to-End Athlete Tracking and Identification on a Minimap (2024)

Vladimir Somers and colleagues. [arXiv full text](https://arxiv.org/abs/2404.11335).

Problem: tracking and identifying athletes in pitch coordinates from broadcast images. Dataset: SoccerNet-GSR. Approach: detection, tracking, camera calibration and identity attributes, evaluated with GS-HOTA combining localization, detection and association. Paper reports 22.26% GS-HOTA on its test set for its baseline. Jersey recognition and pitch localization were major challenges. Portions of the pitch are outside the camera view. Relevant to eventual perception and error propagation; extend with tactical robustness evaluations. Identity and selected full-text results verified. Full methodology review pending.
