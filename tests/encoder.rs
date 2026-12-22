//! The hand-written network and tokenizer against the original ONNX model and tokenizer.

use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
    vector: Vec<f32>,
}

fn cases() -> Vec<Case> {
    serde_json::from_str(include_str!("data/encoder.json")).unwrap()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn encode(text: &str) -> Vec<f32> {
    let model = olgo::model::shared();
    match text.strip_prefix("query: ") {
        Some(rest) => model.query(rest),
        None => model.passages(&[text.strip_prefix("passage: ").unwrap().to_string()], 1).remove(0),
    }
}

#[test]
fn token_ids_match_the_reference() {
    for case in cases() {
        assert_eq!(olgo::model::shared().tokenizer().encode(&case.text, 512), case.ids, "{:?}", case.text);
    }
}

/// The reference rounds activations to 8 bits and this code does not, so they agree closely
/// but not exactly.
#[test]
fn vectors_match_the_reference() {
    for case in cases() {
        let got = encode(&case.text);
        let agreement = cosine(&got, &case.vector);
        println!("{agreement:.5} {:?}", case.text);
        assert!(agreement > 0.98, "{agreement} for {:?}", case.text);
        assert!((cosine(&got, &got) - 1.0).abs() < 1e-5);
    }
}

#[test]
fn threads_do_not_change_the_result_or_the_order() {
    let texts: Vec<String> = (0..9).map(|i| format!("sentence number {i}")).collect();
    let model = olgo::model::shared();
    assert_eq!(model.passages(&texts, 1), model.passages(&texts, 3));
    assert!(model.passages(&[], 3).is_empty());
}
