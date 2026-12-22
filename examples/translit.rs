//! Word accuracy of reading Latin-typed Mongolian. The file has one `latin<TAB>cyrillic`
//! pair per line:  cargo run --release --example translit -- eval/translit.tsv

use std::collections::HashMap;

use olgo::analyze::words;
use olgo::translit;

fn main() {
    let path = std::env::args().nth(1).expect("usage: translit FILE");
    let (mut right, mut offered, mut total, mut lines, mut whole) = (0, 0, 0, 0, 0);
    for line in std::fs::read_to_string(path).expect("readable file").lines() {
        let Some((latin, wanted)) = line.split_once('\t') else { continue };
        let reading = translit::read(latin, &HashMap::new());
        let list = |s: &str| words(s).map(|w| w.1.to_lowercase()).collect::<Vec<_>>();
        let (got, wanted) = (list(&reading.text), list(wanted));
        assert_eq!(got.len(), wanted.len(), "{latin}");
        for ((typed, got), wanted) in list(latin).iter().zip(&got).zip(&wanted) {
            total += 1;
            right += usize::from(got == wanted);
            offered += usize::from(got == wanted || reading.options(typed).contains(wanted));
            if got != wanted {
                println!("{typed}: {got}, should be {wanted}");
            }
        }
        lines += 1;
        whole += usize::from(got == wanted);
    }
    let percent = |n: usize, of: usize| 100.0 * n as f64 / of as f64;
    println!(
        "words: {total}, first reading right {:.1}%, right one offered {:.1}%",
        percent(right, total),
        percent(offered, total)
    );
    println!("sentences: {lines}, all words right {:.1}%", percent(whole, lines));
}
