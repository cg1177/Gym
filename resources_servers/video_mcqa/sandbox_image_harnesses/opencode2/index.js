// SPDX-License-Identifier: Apache-2.0
import { readFileSync } from "node:fs";
import createVideoTools from "/opt/video-mcqa/video_tools.mjs";

export default {
  id: "nemo-video-tools",
  async setup(ctx) {
    const { tool } = await createVideoTools();
    const config = JSON.parse(readFileSync("/opt/video-mcqa/tools.json", "utf8"));
    const sessions = new Map();
    await ctx.tool.transform((registry) => {
      for (const [name, adapter] of Object.entries(tool)) {
        registry.add({
          name,
          description: adapter.description,
          input: { type: "object", properties: adapter.args, required: Object.keys(adapter.args), additionalProperties: false },
          options: { codemode: false },
          async execute(input, call) {
            const result = await adapter.execute(input, { abort: call.signal });
            const files = result.attachments ?? [];
            const usage = sessions.get(call.sessionID) ?? { bytes: 0, images: 0, full: false };
            if (files.length) {
              usage.bytes += files.reduce((total, file) => total + file.url.length, 0);
              usage.images += files.length;
              usage.full ||= usage.bytes > config.max_tool_media_bytes || usage.images > config.max_tool_media_images;
              sessions.set(call.sessionID, usage);
              if (usage.full) {
                return { content: "This episode has reached its tool image limit. Continue with the evidence you have." };
              }
            }
            return {
              content: [
                { type: "text", text: result.output },
                ...files.map(({ url, mime, filename }) => ({ type: "file", uri: url, mime, name: filename })),
              ],
              metadata: result.metadata,
            };
          },
        });
      }
    });
  },
};
