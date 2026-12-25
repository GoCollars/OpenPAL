# OpenPAL Roadmap

OpenPAL v0.1.1 provides the core Parquet-native specification, validator, logical cross-dataset merger, declarative task checks, MLCommons Croissant 1.0 export, and adapters for fifteen public animal datasets.

Planned directions outside the scope of the v0.1.1 release include:

- **External usability & community governance:** Independent dataset conversion trials outside the author team, RFC-style schema change proposals, and formal community governance.
- **Croissant profile extension:** Publishing a formal MLCommons Croissant extension profile capturing animal identity tiers, signal digests, and provenance-aware licence metadata.
- **Perceptual and transform-robust hashing:** Complementary signal fingerprints capable of flagging lossy re-encoding, resampling, trimming, or unit conversions beyond exact decoded waveforms.
- **Veterinary ontology mappers:** Downstream mapping layers connecting preserved `metadata/codes.parquet` labels onto veterinary vocabularies such as VeNom and OMOP-Vet.
- **Expanded ML loaders and multimodal synchrony:** Additional PyTorch split loaders beyond DogMove and CatMeows, alongside cross-device clock alignment helpers as synchronised multimodal archives become available.
