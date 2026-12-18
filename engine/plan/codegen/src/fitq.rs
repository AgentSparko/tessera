//! FITQ 1.0 storage form kernel load registration.

use crate::form::{Load, form};
use tessera_mem::fitq::{
    FITQ_MIX, FITQ_PLAIN8, FITQ_T2, FITQ_T2P5, FITQ_T3, FITQ_T3P5, FITQ_T4, FITQ_T5, FITQ_T6, Fitq,
    FitqMix,
};

impl Load for Fitq {
    fn ty(&self) -> &'static str {
        "uint8_t"
    }
    fn heavy(&self) -> bool {
        true
    }
    fn load(&self, name: &str, index: &str) -> String {
        format!("((float){name}[{index}])")
    }
}

impl Load for FitqMix {
    fn ty(&self) -> &'static str {
        "uint8_t"
    }
    fn heavy(&self) -> bool {
        true
    }
    fn load(&self, name: &str, index: &str) -> String {
        format!("((float){name}[{index}])")
    }
}

form!("fitq_t2" => FITQ_T2);
form!("fitq_t2p5" => FITQ_T2P5);
form!("fitq_t3" => FITQ_T3);
form!("fitq_t3p5" => FITQ_T3P5);
form!("fitq_t4" => FITQ_T4);
form!("fitq_t5" => FITQ_T5);
form!("fitq_t6" => FITQ_T6);
form!("fitq_plain8" => FITQ_PLAIN8);
form!("fitq_mix" => FITQ_MIX);
