//! The slop site in the browser: the model and the page, JSON and chart generators, compiled to
//! wasm and driven from a Web Worker (`web/static/worker.js`).

use slopshadowban::model::{Backing, Model, State};
use slopshadowban::slop::Slop;
use wasm_bindgen::prelude::*;

fn js_err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

/// The packed model file's bytes, in wasm memory. JS fills it in place (`ptr()`, `len()`) as
/// the download streams in, so the ~100 MB never exist twice.
#[wasm_bindgen]
pub struct ModelBytes(Backing);

#[wasm_bindgen]
impl ModelBytes {
    #[wasm_bindgen(constructor)]
    pub fn new(len: usize) -> ModelBytes {
        ModelBytes(Backing::zeroed(len))
    }

    pub fn ptr(&mut self) -> *mut u8 {
        self.0.bytes_mut().as_mut_ptr()
    }

    pub fn len(&mut self) -> usize {
        self.0.bytes_mut().len()
    }
}

#[wasm_bindgen]
pub struct Engine {
    slop: Slop,
    /// For `forward` (the golden check).
    state: State,
}

#[wasm_bindgen]
impl Engine {
    /// `config`: config.json's text; `tokenizer`: tokenizer.json's text; `format`: "packed"
    /// (a file written by `convert`) or a quantization spec for the f32 checkpoint ("f32": as
    /// is; the golden check uses it to test the port without int8 rounding).
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: ModelBytes, config: &str, tokenizer: &str, format: &str) -> Result<Engine, JsError> {
        console_error_panic_hook::set_once();
        slopshadowban::pool::init(1); // no threads in the browser build (yet)
        let model = if format == "packed" {
            Model::from_packed(config, bytes.0)
        } else {
            format.parse().and_then(|spec| Model::from_f32(config, bytes.0, spec))
        }
        .map_err(js_err)?;
        let tok: tokenizers::Tokenizer = tokenizer.parse().map_err(js_err)?;
        Ok(Engine { slop: Slop::new(model, tok).map_err(js_err)?, state: State::new() })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, JsError> {
        Ok(self.slop.tok.encode(text, false).map_err(js_err)?.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, JsError> {
        self.slop.tok.decode(ids, false).map_err(js_err)
    }

    pub fn reset(&mut self) {
        self.state = State::new();
    }

    /// Feed `ids` to the model; logits of every position (`all`) or the last one.
    pub fn forward(&mut self, ids: &[u32], all: bool) -> Vec<f32> {
        self.slop.model.forward(&mut self.state, ids, all)
    }
}
