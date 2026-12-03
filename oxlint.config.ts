import cloudflare from "@cloudflare/oxlint-config";
import { defineConfig } from "oxlint";

export default defineConfig({
  extends: [cloudflare],
  env: cloudflare.env,
  ignorePatterns: [...(cloudflare.ignorePatterns ?? []), ".agents/**"],
  overrides: [
    {
      files: ["test/**"],
      rules: {
        // Tests build wire fixtures and partial fakes by hand and read private state,
        // where production code parses and narrows.
        "quality/no-chained-type-assertions": "off",
        "quality/no-known-value-widening": "off",
        "quality/no-object-parameters": "off",
        "quality/no-unknown-returns": "off",
        "quality/no-unsafe-dictionary-type": "off",
        "typescript/no-unsafe-type-assertion": "off",
        // A helper stays inside the test that uses it.
        "unicorn/consistent-function-scoping": "off",
        // Tests wait with `new Promise((resolve) => setTimeout(resolve, ms))`; the timer
        // handle that executor returns is ignored.
        "no-promise-executor-return": "off",
      },
    },
  ],
});
