#include "hefra/Compiler/Stage1.h"

namespace hefra::compiler {
BatchResult analyzeStage1(const BatchInput &input);
BatchResult templateEvidence(const BatchInput &input);
BatchResult scanArtifact(const BatchInput &input);

uint64_t stage1Capabilities() noexcept {
  return HEFRA_COMPILER_CAP_STAGE1_ANALYZE | HEFRA_COMPILER_CAP_STAGE1_GATE1B;
}

BatchResult runStage1(const BatchInput &input) {
  try {
    switch (input.phase) {
    case HEFRA_COMPILER_STAGE1_ANALYZE:
      if (input.control.starts_with("HFT1"))
        return templateEvidence(input);
      return analyzeStage1(input);
    case HEFRA_COMPILER_STAGE1_DERIVE:
    case HEFRA_COMPILER_STAGE1_REPLAY:
      return scanArtifact(input);
    default:
      return BatchResult::failure(HEFRA_COMPILER_UNSUPPORTED,
                                  "Stage 1 rewrite is not implemented");
    }
  } catch (BatchResult &result) {
    return std::move(result);
  } catch (const std::bad_alloc &) {
    return BatchResult::failure(HEFRA_COMPILER_MEMORY_LIMIT,
                                "Stage 1 working memory exhausted");
  } catch (...) {
    return BatchResult::failure(HEFRA_COMPILER_INTERNAL_ERROR,
                                "unexpected Stage 1 compiler failure");
  }
}
} // namespace hefra::compiler
